"""Round2 Step1: LR-only, budget-conditioned output controller."""
import hashlib
import io
import json
import math
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('/mnt/hdd0/xjy/odtsr_jpeg_round1')
RUN = ROOT / 'runs/step1'
ALPHAS = [0., .25, .5, .75, 1.]
RATES = [.4541, 1.1334]


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def manifest():
    return json.loads((ROOT / 'configs/manifest.json').read_text())


def rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def tensor(im):
    return torch.from_numpy(np.asarray(im, dtype=np.float32).copy()).permute(2, 0, 1) / 255.


def assets(row):
    lr, gt, sr = (rgb(ROOT / row[k]) for k in ('lr', 'hr', 'sr'))
    assert gt.size == sr.size == (lr.width * 4, lr.height * 4)
    b = lr.resize(gt.size, Image.Resampling.BICUBIC)
    return lr, gt, b, sr


def blend(b, s, alpha):
    if np.ndim(alpha):
        alpha = np.asarray(alpha, dtype=np.float32)[..., None]
    ba, sa = np.asarray(b, np.float32), np.asarray(s, np.float32)
    return Image.fromarray(np.rint(np.clip(ba + alpha * (sa-ba), 0, 255)).astype(np.uint8))


def alpha_map(grid, width, height):
    raw = np.repeat(np.repeat(grid, 256, 0), 256, 1)[:height, :width]
    return gaussian_filter(raw, 16., mode='nearest', truncate=3.)


def encode(im, q):
    f = io.BytesIO()
    im.save(f, 'JPEG', quality=q, subsampling=0, optimize=False, progressive=False)
    return f.getvalue()


class Curve:
    """Always exhaustive integer-Q rate search; no quality-based Q selection."""
    def __init__(self, im):
        self.im = im
        self.rates = {q: 8*len(encode(im, q))/(im.width*im.height) for q in range(1, 101)}

    def decoded(self, q):
        return Image.open(io.BytesIO(encode(self.im, q))).convert('RGB')

    def bracket(self, target):
        low = [q for q, r in self.rates.items() if r <= target]
        high = [q for q, r in self.rates.items() if r >= target]
        if not low or not high:
            return None
        lo = min(low, key=lambda q: (target-self.rates[q], q))
        hi = min(high, key=lambda q: (self.rates[q]-target, q))
        r0, r1 = self.rates[lo], self.rates[hi]
        return lo, hi, (target-r0)/(r1-r0) if r1 != r0 else 0.

    def nearest(self, target):
        return min(self.rates, key=lambda q: (abs(self.rates[q]-target), q))


class Controller(nn.Module):
    """RGB + log budget -> five probabilities on fixed 64-LR-pixel cells."""
    def __init__(self):
        super().__init__()
        layers = []
        channels = [4, 24, 32, 48, 64, 64, 64]
        for a, b in zip(channels[:-1], channels[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.SiLU()]
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 5, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('levels', torch.tensor(ALPHAS).view(1, 5, 1, 1))

    def forward(self, lr, rate):
        n, _, h, w = lr.shape
        rate = torch.as_tensor(rate, dtype=lr.dtype, device=lr.device).reshape(-1)
        if len(rate) == 1:
            rate = rate.expand(n)
        cond = torch.log(rate / RATES[0]) / math.log(RATES[1]/RATES[0])
        x = torch.cat([lr*2-1, cond[:, None, None, None].expand(n, 1, h, w)], 1)
        x = F.pad(x, (0, (-w) % 64, 0, (-h) % 64), mode='replicate')
        logits = self.head(self.encoder(x))
        alpha = (logits.softmax(1) * self.levels).sum(1)
        return logits, alpha


def objective(logits, alpha, cost, areas):
    target = torch.softmax(-(cost - cost.amin(1, keepdim=True)) / .02, 1)
    ce = -(target * logits.log_softmax(1)).sum(1)
    ce = (ce * areas).sum() / areas.sum()
    tv = alpha.new_zeros(())
    if alpha.shape[-1] > 1:
        tv = tv + (alpha[..., 1:] - alpha[..., :-1]).abs().mean()
    if alpha.shape[-2] > 1:
        tv = tv + (alpha[..., 1:, :] - alpha[..., :-1, :]).abs().mean()
    return ce + .01*tv
