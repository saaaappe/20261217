"""
    单步模型 任意分辨率超分 推理代码
    注意分块大小要和训练时一致
"""
import os
import sys
sys.path.insert(0, "/mnt/hdd0/xjy/odtsr_jpeg_round1/repos/ODTSR/examples/qwen_image")
sys.path.insert(0, "/mnt/hdd0/xjy/odtsr_jpeg_round1/repos/ODTSR")
import argparse
import time
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import transforms
import glob
from PIL import Image
from generator import Generator
from wavelet_color_fix import adain_color_fix, wavelet_color_fix

def adaptive_pad(img, tilesize, stride):
    w, h = img.size
    pad_h = (tilesize - h) if h <= tilesize else ((h - tilesize + stride - 1) // stride) * stride + tilesize - h
    pad_w = (tilesize - w) if w <= tilesize else ((w - tilesize + stride - 1) // stride) * stride + tilesize - w

    new_w = w + pad_w
    new_h = h + pad_h

    new_img = Image.new(img.mode, (new_w, new_h), color=0)
    new_img.paste(img, (0, 0))
    return new_img

@torch.no_grad()
def test(args):
    # Establish the CUDA context before the lengthy CPU weight conversion so
    # other users can see this worker in nvidia-smi during initialization.
    cuda_context_marker = torch.empty(1, device=args.device)
    tilesize = 64
    tile_stride = tilesize - tilesize // 4
    
    weight_dtype = torch.bfloat16

    pretrained_qwen_path = os.environ["qwen_path"]

    sd_safe_tensor_path_json_format = f'''[
        [
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00001-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00002-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00003-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00004-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00005-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00006-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00007-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00008-of-00009.safetensors",
            "{pretrained_qwen_path}/transformer/diffusion_pytorch_model-00009-of-00009.safetensors"
        ],
        [
            "{pretrained_qwen_path}/text_encoder/model-00001-of-00004.safetensors",
            "{pretrained_qwen_path}/text_encoder/model-00002-of-00004.safetensors",
            "{pretrained_qwen_path}/text_encoder/model-00003-of-00004.safetensors",
            "{pretrained_qwen_path}/text_encoder/model-00004-of-00004.safetensors"
        ],
        "{pretrained_qwen_path}/vae/diffusion_pytorch_model.safetensors"
    ]'''

    model = Generator(
        torch_dtype = torch.bfloat16,
        pretrained_weights=sd_safe_tensor_path_json_format,
        tokenizer_path = f"{pretrained_qwen_path}/tokenizer",
        learning_rate=0,
        use_gradient_checkpointing=False,
        pretrained_ckpt_path_gen = args.trained_ckpt,
        device=args.device,
        use_vram_management=args.vram_management,
        vram_limit=args.vram_limit,
    )
    
    model.pipe.requires_grad_(False)
    if args.vram_management:
        model.device = torch.device(args.device)
        model.pipe.device = model.device
    else:
        model = model.to(device=args.device)
        model.device = next(model.parameters()).device
        model.pipe.device = model.device
    
    image_extensions = ['*.png', '*.jpg', '*.jpeg']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(args.input_path, '**', ext), recursive=True))
    
    image_paths = sorted(image_paths)
    print("total len:", len(image_paths))
    
    range_parts = args.start_end.split(',')
    start_idx = int(range_parts[0]) if range_parts[0] else 0
    end_idx = int(range_parts[1]) if len(range_parts) > 1 and range_parts[1] else None

    if end_idx is not None:
        image_paths = image_paths[start_idx:end_idx]
    else:
        image_paths = image_paths[start_idx:]

    os.makedirs(args.output_path, exist_ok=True)

    if args.skip_existing:
        image_paths = [
            path for path in image_paths
            if not os.path.exists(os.path.join(
                args.output_path,
                f"{os.path.splitext(os.path.basename(path))[0]}.png",
            ))
        ]
    if not image_paths:
        raise RuntimeError("No input images remain after range and resume filtering.")

    # Run one unmeasured warm-up without writing it, then process the real list.
    image_paths.insert(0, image_paths[0])
    timed_start = None

    for idx,img_path in enumerate(image_paths):
        if idx == 1:
            timed_start = time.perf_counter()

        # 读取并转换图像
        print(f'deal {img_path}')
        filename_without_extension = os.path.splitext(os.path.basename(img_path))[0]
        res_path = os.path.join(args.output_path, f"{filename_without_extension}.png")
        print(f"will save to {res_path} \n")

        img = Image.open(img_path).convert('RGB')
        w,h = img.size
        w_desti = round(w * args.scale)
        h_desti = round(h * args.scale)

        upsampled_img = img.resize((w_desti, h_desti), Image.BICUBIC)
        img = adaptive_pad(upsampled_img, tilesize=tilesize * 8, stride=tile_stride * 8)
        
        # get caption
        prompt = args.prompt
        
        # def get_prompt_given_name(imgpath):
        #     name = os.path.splitext(os.path.basename(imgpath))[0]
        #     txtpath = os.path.join('xxxxxxx/datasets/realsr/1/prompt', f"{name}.txt")
        #     # 获得txt内容
        #     with open(txtpath, 'r') as f:
        #         prompt = f.read()
        #     return prompt

        # prompt = get_prompt_given_name(img_path)
        print("prompt:", prompt)

        res_img = model.infer(
            prompt = prompt,
            negative_prompt = "",
            condition_image = img,
            cfg_scale = args.cfg,
            fidelity = 1.0,
            tiled = True,
            tile_size = tilesize,
            tile_stride = tile_stride
        )

        cropped_image = res_img.crop((0, 0, w_desti, h_desti))

        if args.align_method == 'adain':
            output_pil = adain_color_fix(target=cropped_image, source=upsampled_img)
            print("use adain color fix")
        elif args.align_method == 'wavelet':
            output_pil = wavelet_color_fix(target=cropped_image, source=upsampled_img)
            print("use wavelet color fix")
        else:
            output_pil = cropped_image
            print("no color fix")
        if idx > 0:
            temporary = res_path + ".tmp"
            output_pil.save(temporary, format="PNG")
            os.replace(temporary, res_path)
            print(f"SR_COMPLETE {res_path}", flush=True)

    if timed_start is not None:
        end = time.perf_counter()
        print(f"总耗时: {end - timed_start:.6f} 秒")


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a test script.")
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to input images.",
    )
    parser.add_argument(
        "--trained_ckpt",
        type=str,
        required=True,
        help="Path to trained_ckpt.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./test_outputs",
        help="Path to save the results.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="sr scale",
    )
    parser.add_argument(
        "--cfg",
        type=float,
        default=1.0,
        help="cfg",
    )
    parser.add_argument(
        "--start_end",
        type=str,
        default="0,",
        help="index range",
    )
    parser.add_argument(
        "--align_method",
        type=str,
        default="adain",
        help="color align method, adain or wavelet",
    )
    parser.add_argument("--prompt", type=str, default="", help="Positive prompt.")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device.")
    parser.add_argument(
        "--vram_management",
        action="store_true",
        help="Enable layer-wise CPU offload for 24 GB GPUs.",
    )
    parser.add_argument(
        "--vram_limit",
        type=float,
        default=0.0,
        help="Persistent VRAM allowance in GiB; 0 minimizes VRAM use.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip outputs that already exist, allowing a long run to resume.",
    )
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    test(args)
