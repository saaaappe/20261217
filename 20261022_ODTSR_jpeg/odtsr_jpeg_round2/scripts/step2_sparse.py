"""Masked inference for the frozen ODTSR generator used in Round2 Step1."""

import json
import sys
from contextlib import contextmanager
from time import perf_counter

from common import OLD, torch, np, Image, blend

REPO = OLD / 'repos/ODTSR'
sys.path[:0] = [str(REPO), str(REPO / 'examples/qwen_image')]
from generator import Generator
from wavelet_color_fix import wavelet_color_fix
from diffsynth.models.tiler import TileWorker

TILE = 64
STRIDE = 48


@contextmanager
def timing(times, name):
    torch.cuda.synchronize()
    start = perf_counter()
    yield
    torch.cuda.synchronize()
    times[name] = perf_counter() - start


def positions(width, height):
    return [(y, x) for y in range(0, max(0, height - TILE * 8) + STRIDE * 8, STRIDE * 8)
            for x in range(0, max(0, width - TILE * 8) + STRIDE * 8, STRIDE * 8)]


def padded_image(bicubic, tiles):
    height, width = tiles[-1]
    padded = Image.new('RGB', (width + TILE * 8, height + TILE * 8))
    padded.paste(bicubic, (0, 0))
    return padded


def load_generator():
    qwen = OLD / 'models/Qwen-Image'
    shards = [sorted(map(str, (qwen / subdir).glob('*.safetensors')))
              for subdir in ('transformer', 'text_encoder')]
    if [len(group) for group in shards] != [9, 4]:
        raise RuntimeError('Missing frozen Qwen-Image shards')
    weights = [*shards, str(qwen / 'vae/diffusion_pytorch_model.safetensors')]
    model = Generator(
        torch_dtype=torch.bfloat16, pretrained_weights=json.dumps(weights),
        tokenizer_path=str(qwen / 'tokenizer'), learning_rate=0,
        use_gradient_checkpointing=False, pretrained_ckpt_path_gen=str(OLD / 'models/ODTSR/weight.pth'),
        device='cuda', use_vram_management=True, vram_limit=0,
    )
    model.pipe.requires_grad_(False)
    model.device = model.pipe.device = torch.device('cuda')
    return model


class SparseInference:
    def __init__(self, model, bicubic):
        self.model = model
        self.bicubic = bicubic
        self.tiles = positions(*bicubic.size)
        self.padded = padded_image(bicubic, self.tiles)
        self.worker = TileWorker()

    def original(self):
        output = self.model.infer('', '', self.padded, 1., 1., True, TILE, STRIDE)
        return self.postprocess(output, range(len(self.tiles)))

    def postprocess(self, image, indices):
        width, height = self.bicubic.size
        image = wavelet_color_fix(target=image.crop((0, 0, width, height)), source=self.bicubic)
        if len(indices) == len(self.tiles):
            return image
        # Fade the color-corrected residual over 16 HR pixels inside the covered union.
        from scipy.ndimage import distance_transform_edt

        covered = np.zeros((height, width), dtype=bool)
        for i in indices:
            y, x = self.tiles[i]
            covered[y:y + TILE * 8, x:x + TILE * 8] = True
        distance = distance_transform_edt(covered)
        return blend(self.bicubic, image, np.minimum(distance / 16, 1).astype(np.float32))

    def prepare(self, times):
        pipe = self.model.pipe
        width, height = self.padded.size
        shared = dict(cfg_scale=1., input_image=None, condition_image=self.padded,
                      height=height, width=width, seed=42, rand_device=pipe.device,
                      tiled=True, tile_size=TILE, tile_stride=STRIDE)
        pos, neg = {'prompt': ''}, {'negative_prompt': ''}
        for unit, name in zip(pipe.units, ('setup', 'noise', 'vae_encode', 'prompt')):
            with timing(times, name):
                if unit.onload_model_names is not None:
                    pipe.load_models_to_device(unit.onload_model_names)
                shared, pos, neg = pipe.unit_runner(unit, pipe, shared, pos, neg)
        with timing(times, 'condition_encode'):
            pipe.load_models_to_device(['new_vae'])
            learned = pipe.new_vae.encode(shared['condition_rgb'], tiled=True,
                                          tile_size=TILE * 8, tile_stride=STRIDE * 8)
            timestep = pipe.scheduler.timesteps[750:751].to(device=pipe.device)
            sigma = pipe.scheduler.sigmas[750:751].to(device=pipe.device, dtype=torch.bfloat16)
            noisy = pipe.scheduler.add_noise(learned.detach(), shared['noise'], timestep)
        return noisy, shared['condition_latents'], timestep, sigma, pos

    def predict(self, state, indices, times):
        pipe = self.model.pipe
        noisy, fallback, timestep, _, pos = state
        predictions = {}
        with timing(times, 'dit'):
            pipe.load_models_to_device(['dit'])
            inputs = self.worker.tile(torch.cat((noisy, fallback), dim=1), TILE, STRIDE,
                                      noisy.device, noisy.dtype)
            for i in indices:
                noisy_tile, cond_tile = inputs[..., i].contiguous().chunk(2, dim=1)
                predictions[i] = pipe.model_fn(pipe.dit, noisy_tile, cond_tile, timestep,
                                               pos['prompt_emb'], pos['prompt_emb_mask'],
                                               height=TILE * 8, width=TILE * 8)
        return predictions

    def render(self, state, predictions, indices, times):
        if not indices:
            return self.bicubic.copy()
        pipe = self.model.pipe
        noisy, fallback, _, sigma, _ = state
        _, _, height, width = noisy.shape
        prototype = predictions[indices[0]]
        with timing(times, 'latent_fusion'):
            empty = torch.zeros_like(prototype)
            keep = set(indices)
            stack = torch.stack([predictions[i] if i in keep else empty
                                 for i in range(len(self.tiles))], dim=-1)
            pred = self.worker.untile(stack, height, width, TILE, STRIDE, STRIDE // 2,
                                      noisy.device, noisy.dtype)
            if len(indices) == len(self.tiles):
                latent = noisy + (-sigma) * pred
            else:
                # Fold the selected tiles' weight against the full grid. Zero
                # coverage therefore takes the original VAE latent exactly.
                weights = noisy.new_tensor([i in keep for i in range(len(self.tiles))])
                weights = weights.reshape(1, 1, 1, 1, -1).expand(1, 1, TILE, TILE, -1)
                coverage = self.worker.untile(weights, height, width, TILE, STRIDE,
                                              STRIDE // 2, noisy.device, noisy.dtype)
                latent = noisy * coverage + fallback * (1 - coverage) + (-sigma) * pred
            if not torch.isfinite(latent).all().item():
                raise RuntimeError('Nonfinite fused latents')
        with timing(times, 'vae_decode'):
            pipe.load_models_to_device(['vae'])
            decoded = pipe.vae.decode(latent, device=pipe.device, tiled=True,
                                      tile_size=TILE, tile_stride=STRIDE)
            image = pipe.vae_output_to_image(decoded)
            pipe.load_models_to_device([])
        with timing(times, 'postprocess'):
            return self.postprocess(image, indices)

    @torch.inference_mode()
    def run(self, indices, times):
        indices = tuple(sorted(set(indices)))
        if any(not 0 <= index < len(self.tiles) for index in indices):
            raise ValueError('Tile index out of range')
        if not indices:
            return self.bicubic.copy(), 0
        state = self.prepare(times)
        predictions = self.predict(state, indices, times)
        return self.render(state, predictions, indices, times), len(predictions)
