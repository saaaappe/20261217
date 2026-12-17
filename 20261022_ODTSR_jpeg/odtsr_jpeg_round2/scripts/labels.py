"""Build independent-region cost supervision from actual full-image JPEG curves."""
import argparse
import math
import time
import json
import numpy as np
import torch
import lpips
from common import *


class Labeler:
    def __init__(self):
        self.metric = lpips.LPIPS(net='alex', version='0.1', spatial=True).eval().cuda()
        self.metric.requires_grad_(False)

    @torch.inference_mode()
    def one(self, row, dest):
        lr, gt, b, sr = assets(row)
        h, w = gt.height, gt.width
        gh, gw = math.ceil(h/256), math.ceil(w/256)
        gt_t = tensor(gt)[None].cuda()*2-1
        costs = np.zeros((2, 5, gh, gw), np.float32)
        valid = np.ones(2, bool)
        metadata = []
        for ai, alpha in enumerate(ALPHAS):
            curve = Curve(blend(b, sr, alpha))
            cache = {}
            def score(q):
                if q not in cache:
                    image = tensor(curve.decoded(q))[None].cuda()*2-1
                    heat = self.metric(image, gt_t)[0, 0].cpu().numpy()
                    cache[q] = np.array([[heat[y:y+256, x:x+256].mean()
                                          for x in range(0, w, 256)]
                                         for y in range(0, h, 256)], dtype=np.float32)
                return cache[q]
            for ri, rate in enumerate(RATES):
                bracket = curve.bracket(rate)
                metadata.append(dict(alpha=alpha, target=rate, bracket=bracket,
                                     rates=curve.rates if ri == 0 else None))
                if bracket is None:
                    valid[ri] = False
                    continue
                lo, hi, weight = bracket
                costs[ri, ai] = (1-weight)*score(lo) + weight*score(hi)
        assert np.isfinite(costs).all()
        areas = np.array([[min(256, h-y)*min(256, w-x) for x in range(0, w, 256)]
                         for y in range(0, h, 256)], dtype=np.float32)
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f, costs=costs, valid=valid, areas=areas)
        dest.with_suffix('.tmp').replace(dest)
        save_json(dest.with_suffix('.json'), dict(id=row['id'], split=row['split'],
                  valid=valid.tolist(), encodes=metadata, sr_sha256=sha(ROOT/row['sr'])))
        print(f"LABEL_COMPLETE {row['id']} valid={valid.tolist()}", flush=True)


def main():
    torch.set_num_threads(4)
    labeler = Labeler()
    pending = [r for r in manifest() if not (RUN/f"labels/{r['id']}.npz").exists()]
    while pending:
        ready = [r for r in pending if (ROOT/r['sr']).exists()]
        if not ready:
            if (RUN/'sr_complete.json').exists():
                raise RuntimeError('SR producer completed but source files are missing')
            time.sleep(15)
            continue
        for row in ready:
            labeler.one(row, RUN/f"labels/{row['id']}.npz")
            pending.remove(row)
            save_json(RUN/'labels_progress.json', dict(time=now(), complete=800-len(pending), remaining=len(pending)))
    save_json(RUN/'labels_complete.json', dict(time=now(), sources=800))


if __name__ == '__main__':
    main()
