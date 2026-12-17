"""Native LR router aligned to the frozen ODTSR latent tile grid."""
import os
import random

from common import ROOT, RATES, np, rgb, save_json, tensor, torch
from torch import nn
from torch.nn import functional as F
from step2_sparse import TILE, STRIDE

# ODTSR tiles span 8 RGB pixels per latent unit and LR is x4.
PATCH = TILE * 2
STEP = STRIDE * 2
DOWNSAMPLE = 8


class TileRouter(nn.Module):
    def __init__(self, use_bpp):
        super().__init__()
        self.use_bpp = use_bpp
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1), nn.GroupNorm(4, 48), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(50, 48), nn.SiLU(), nn.Linear(48, 1))

    def features(self, lr, positions):
        height, width = lr.shape[-2:]
        end_y, end_x = positions[-1]
        target_h, target_w = end_y // 4 + PATCH, end_x // 4 + PATCH
        pad = (0, target_w-width, 0, target_h-height)
        pixels = F.pad(lr * 2 - 1, pad, mode='replicate')
        valid = F.pad(torch.ones_like(lr[:, :1]), pad)
        valid = F.avg_pool2d(valid, DOWNSAMPLE)
        encoded = self.encoder(pixels)
        kernel, stride = PATCH // DOWNSAMPLE, STEP // DOWNSAMPLE
        pooled = F.avg_pool2d(encoded * valid, kernel, stride) / F.avg_pool2d(valid, kernel, stride)
        features = pooled[0].flatten(1).T.contiguous()
        if len(features) != len(positions):
            raise ValueError(f'Router grid has {len(features)} tiles, expected {len(positions)}')
        return features

    def score(self, features, ratio, rate):
        condition = np.log(rate / RATES[0]) / np.log(RATES[1] / RATES[0]) if self.use_bpp else 0.
        auxiliary = features.new_tensor([ratio, condition]).expand(len(features), -1)
        return self.head(torch.cat((features, auxiliary), dim=-1))[:, 0]

    def forward(self, lr, positions, ratio, rate):
        return self.score(self.features(lr, positions), ratio, rate)


def top_tiles(router, lr, positions, ratio, rate, device='cuda'):
    logits = router(tensor(lr)[None].to(device), positions, ratio, rate).detach().cpu().tolist()
    order = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
    return tuple(sorted(order[:round(ratio*len(positions))]))


def pairwise_loss(logits, indices):
    keep = torch.zeros(len(logits), device=logits.device, dtype=torch.bool)
    keep[list(indices)] = True
    return F.softplus(logits[~keep, None] - logits[keep][None, :]).mean()


def train_routers(out, labels, rows, config):
    models = {}
    for name, use_bpp in [('lr_router', False), ('lr_bpp_router', True)]:
        path = out / f'{name}.pt'
        torch.manual_seed(config['seed'])
        router = TileRouter(use_bpp).cuda()
        if path.exists():
            router.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            models[name] = router.eval()
            continue
        optimizer = torch.optim.AdamW(router.parameters(), lr=config['lr'],
                                      weight_decay=config['weight_decay'])
        order = list(labels)
        shuffler = random.Random(config['seed'])
        history = []
        for epoch in range(config['epochs']):
            shuffler.shuffle(order)
            values = []
            for source in order:
                example = labels[source]
                lr = rgb(ROOT / rows[source]['lr'])
                features = router.features(tensor(lr)[None].cuda(), example['tile_positions'])
                losses = [pairwise_loss(router.score(features, row['ratio'], row['rate']), row['mask'])
                          for row in example['records'] if row['method'] == 'hr_search']
                if not losses:
                    continue
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite {name} loss on {source}')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(router.parameters(), 1.)
                optimizer.step()
                values.append(float(loss.detach().cpu()))
            if not values:
                raise RuntimeError('No usable teacher labels')
            history.append(float(np.mean(values)))
            print(f'{name} epoch {epoch + 1}: {history[-1]:.6f} ({len(values)} sources)', flush=True)
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / f'{name}_loss.json', history)
        temporary = path.with_suffix('.pt.tmp')
        torch.save({key: value.detach().cpu() for key, value in router.state_dict().items()}, temporary)
        os.replace(temporary, path)
        models[name] = router.eval()
    return models
