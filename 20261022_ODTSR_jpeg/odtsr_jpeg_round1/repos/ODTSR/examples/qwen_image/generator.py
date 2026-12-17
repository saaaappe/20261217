import os
import torch
from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from base import BaseModelForT2ILoRA
from odtsr_layers import replace_linear_with_duallora, DualLoRALinear, LinearFP8Wrapper
from einops import rearrange
import json
from copy import deepcopy


class AutoWrappedODTSRModule(torch.nn.Module):
    """Run one mixed-precision ODTSR wrapper on GPU while storing it on CPU."""
    def __init__(self, module, offload_device, computation_device, **kwargs):
        super().__init__()
        self.module = module.to(device=offload_device)
        self.offload_device = offload_device
        self.computation_device = computation_device

    def offload(self):
        self.module.to(device=self.offload_device)

    def onload(self):
        # Keeping these wrappers on CPU prevents all FP8 base weights and BF16
        # DualLoRA weights from becoming resident at the same time.
        pass

    def forward(self, *args, **kwargs):
        module = deepcopy(self.module).to(device=self.computation_device)
        return module(*args, **kwargs)

class Generator(BaseModelForT2ILoRA):
    def __init__(
        self,
        torch_dtype=torch.float16, pretrained_weights=None, tokenizer_path = None,
        learning_rate=1e-4, use_gradient_checkpointing=True,
        pretrained_ckpt_path_gen = None,
        device="cuda", use_vram_management=False, vram_limit=0.0,
    ):
        super().__init__(learning_rate=learning_rate, use_gradient_checkpointing=use_gradient_checkpointing)
        model_configs = []
        if pretrained_weights is not None:
            pretrained_weights = json.loads(pretrained_weights)
            for path in pretrained_weights:
                model_configs += [ModelConfig(path=path, offload_device="cpu")]
    
        if tokenizer_path is not None:
            self.pipe = QwenImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=ModelConfig(tokenizer_path))
        else:
            self.pipe = QwenImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs)

        # Reset training scheduler (do it in each training step)
        self.pipe.scheduler.set_timesteps(1000, training=True)
        
        self.pipe.freeze_except([])

        # copy a new vae
        self.pipe.new_vae = deepcopy(self.pipe.vae)
        self.unfrozen(self.pipe.new_vae.encoder, type(self.pipe.new_vae.encoder.conv_in))

        # 结构修改 & fp8降低显存
        lora_base_model = 'dit' # hard core
        lora_rank = 128
        self.add_custom_dual_lora(
            getattr(self.pipe, lora_base_model),
            lora_rank=lora_rank
        )

        # 推理prompt用于初始化可训练的embeding
        # inputs_posi = {"prompt": "High Contrast, highly detailed, hyper detailed photo - realistic maximum detail, ultra HD, extreme meticulous detailing, skin pore detailing, hyper sharpness, perfect without deformations."}
        # pre_saved_prompt_emb = self.pipe.units[-1].process(self.pipe, **inputs_posi)
        # key: prompt_emb, prompt_emb_mask
        # print(pre_saved_prompt_emb.keys())

        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        if pretrained_ckpt_path_gen:
            state_dict = torch.load(pretrained_ckpt_path_gen, map_location='cpu')
            incompatible = self.load_state_dict(state_dict, strict=False)
            print("missing keys:", incompatible.missing_keys)
            print("unexpected keys:", incompatible.unexpected_keys)

        if use_vram_management:
            self.enable_odtsr_vram_management(vram_limit=vram_limit)

    def enable_odtsr_vram_management(self, vram_limit=0.0):
        from diffsynth.models.qwen_image_dit import RMSNorm
        from diffsynth.models.qwen_image_vae import QwenImageRMS_norm
        from diffsynth.vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding, Qwen2RMSNorm

        self.pipe.vram_management_enabled = True
        common = dict(
            offload_device="cpu",
            onload_device="cpu",
            computation_dtype=self.pipe.torch_dtype,
            computation_device=self.pipe.device,
        )

        text_dtype = next(iter(self.pipe.text_encoder.parameters())).dtype
        enable_vram_management(
            self.pipe.text_encoder,
            module_map={
                torch.nn.Linear: AutoWrappedLinear,
                torch.nn.Embedding: AutoWrappedModule,
                Qwen2_5_VLRotaryEmbedding: AutoWrappedModule,
                Qwen2RMSNorm: AutoWrappedModule,
            },
            module_config=dict(common, offload_dtype=text_dtype, onload_dtype=text_dtype),
            vram_limit=vram_limit,
        )

        dit_dtype = next(iter(self.pipe.dit.parameters())).dtype
        enable_vram_management(
            self.pipe.dit,
            module_map={
                DualLoRALinear: AutoWrappedODTSRModule,
                LinearFP8Wrapper: AutoWrappedODTSRModule,
                RMSNorm: AutoWrappedModule,
                torch.nn.Linear: AutoWrappedLinear,
            },
            module_config=dict(common, offload_dtype=dit_dtype, onload_dtype=dit_dtype),
            vram_limit=vram_limit,
        )

        for vae in (self.pipe.vae, self.pipe.new_vae):
            vae_dtype = next(iter(vae.parameters())).dtype
            enable_vram_management(
                vae,
                module_map={
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                    QwenImageRMS_norm: AutoWrappedModule,
                },
                module_config=dict(common, offload_dtype=vae_dtype, onload_dtype=vae_dtype),
                vram_limit=vram_limit,
            )

    def unfrozen(self, model, target_cls):
        for name, module in model.named_modules():
            # time_conv单帧用不到 在不开启find_unused_parameters的情况下会报错
            if isinstance(module, target_cls) and 'time_conv' not in name:
                for p in module.parameters():
                    p.requires_grad = True

    def add_custom_dual_lora(self, model, lora_rank):
        patterns = [
            "img_in",
            "img_mod.1",
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "to_out.0",
            "img_mlp.net.0.proj",
            "img_mlp.net.2",
        ]
        replace_linear_with_duallora(model, patterns, rank=lora_rank, alpha1=0, alpha2=lora_rank, use_fp8 = True)

    def configure_optimizers(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.pipe.parameters())
        # opt = torch.optim.AdamW(trainable_modules, lr=self.learning_rate, betas=(0.9, 0.95), weight_decay=0)
        # opt = torch.optim.Adam(trainable_modules, lr=self.learning_rate, betas=(0.0, 0.9))
        opt = torch.optim.RMSprop(
            trainable_modules,
            lr=self.learning_rate,
            alpha=0.9,  # 对应 Adam 的 beta2
            momentum=0.0  # 对应 Adam 的 beta1=0.0
        )
        return opt
    
    def forward(self, noisy_latents, condition_latent, timestep, prompt_emb, prompt_emb_mask):
        b,c,h,w = noisy_latents.shape
        out = self.pipe.model_fn(self.pipe.dit, 
                                 noisy_latents,
                                 condition_latent,
                                 timestep,
                                 prompt_emb,
                                 prompt_emb_mask,
                                 h*8,
                                 w*8,
                                 use_gradient_checkpointing=True
                                 )
        return out

    @torch.no_grad()
    def infer(self,
              prompt,
              negative_prompt,
              condition_image, # already paded
              cfg_scale,
              fidelity,
              tiled,
              tile_size,
              tile_stride):
        
        # Parameters
        inputs_posi = {
            "prompt": prompt,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
        }
        inputs_shared = {
            "cfg_scale": cfg_scale,
            "input_image": None,
            "condition_image": condition_image,
            "height": condition_image.size[1], "width": condition_image.size[0],
            "seed": 42, "rand_device": self.device,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
        }
        
        for unit in self.pipe.units:
            if unit.onload_model_names is not None:
                self.pipe.load_models_to_device(unit.onload_model_names)
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
        
        lq_latents = inputs_shared['condition_latents']
        self.pipe.load_models_to_device(['new_vae'])
        new_lq_latents = self.pipe.new_vae.encode(inputs_shared['condition_rgb'], tiled=tiled, tile_size=tile_size * 8, tile_stride=tile_stride* 8)
        noise = inputs_shared['noise']
        posi_prompt_emb = {}
        posi_prompt_emb['prompt_emb'] = inputs_posi['prompt_emb']
        posi_prompt_emb['prompt_emb_mask'] = inputs_posi['prompt_emb_mask']
        nega_prompt_emb = {}
        nega_prompt_emb['prompt_emb'] = inputs_nega['prompt_emb']
        nega_prompt_emb['prompt_emb_mask'] = inputs_nega['prompt_emb_mask']

        start_timestep = 750
        fixed_timestep_id = torch.randint(start_timestep, start_timestep + 1, (1,))
        fixed_timestep = self.pipe.scheduler.timesteps[fixed_timestep_id].to(device=self.device)
        one_step_sigma = self.pipe.scheduler.sigmas[fixed_timestep_id].to(dtype=torch.bfloat16, device=self.device)

        fidelity_timestep_id = int(start_timestep + fidelity * (1000 - start_timestep) + 0.5)
        if fidelity_timestep_id == 1000:
            pass
        else:
            fidelity_timestep_id = torch.randint(fidelity_timestep_id, fidelity_timestep_id + 1, (1,))
            fidelity_timestep = self.pipe.scheduler.timesteps[fidelity_timestep_id].to(device=self.device)
            lq_latents = self.pipe.scheduler.add_noise(lq_latents.detach(), noise, fidelity_timestep)
        
        print(fidelity_timestep_id)

        noisy_latents = self.pipe.scheduler.add_noise(new_lq_latents.detach(), noise, fixed_timestep)
        b,c,h,w = noisy_latents.shape
            
        # Inference
        self.pipe.load_models_to_device(['dit'])
        noise_pred_posi = self.pipe.model_fn(self.pipe.dit, noisy_latents, lq_latents, fixed_timestep,
                                             **posi_prompt_emb, height=h * 8, width=w * 8, tiled = tiled, tile_size=tile_size, tile_stride=tile_stride)
        if cfg_scale != 1.0:
            noise_pred_nega = self.pipe.model_fn(self.pipe.dit, noisy_latents, lq_latents, fixed_timestep,
                                             **nega_prompt_emb, height=h * 8, width=w * 8, tiled = tiled, tile_size=tile_size, tile_stride=tile_stride)
            noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
        else:
            noise_pred = noise_pred_posi

        # one step prediction
        training_pred = noisy_latents + (0 - one_step_sigma) * noise_pred
        
        # Decode
        self.pipe.load_models_to_device(['vae'])
        image = self.pipe.vae.decode(training_pred, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        image = self.pipe.vae_output_to_image(image)
        self.pipe.load_models_to_device([])

        return image
