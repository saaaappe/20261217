"""Frozen, CPU-only teacher audit. Never train or read reserved DIV2K-valid.

Direct teachers are evaluated on all 80 development sources. A fixed first-eight
subset receives one whole-image-JPEG coordinate sweep from the best scalar.
Provisional rate brackets use a shortlist; every accepted move and endpoint is
audited with an exhaustive Q=1..100 scan. Rejected moves can be missed by the
shortlist, so the searched teacher is a feasible reference, never an upper bound.
"""
import argparse
import concurrent.futures as cf
import csv
import io
import json
import math
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

from common import ROOT, RUN, ALPHAS, RATES, alpha_map, assets, blend, encode, manifest, now, save_json, sha, tensor

OUT = ROOT / 'runs/teacher_diagnostic_v1'
PROTOCOL = ROOT / 'configs/teacher_diagnostic_v1.json'
SEED = 20261109
EPS = 1e-5
METRIC = None
ENCODER = None


def freeze():
    if PROTOCOL.exists():
        return json.loads(PROTOCOL.read_text())
    rows = [r for r in manifest() if r['split'] == 'dev']
    assert len(rows) == 80 and all(1 <= int(r['id']) <= 800 for r in rows)
    protected = [ROOT/'configs/manifest.json', ROOT/'configs/protocol.json',
                 RUN/'checkpoints/best.pt', RUN/'checkpoints/latest.pt',
                 RUN/'dev/best/metrics.json', RUN/'history.jsonl']
    protected += list((ROOT/'scripts').glob('*.py'))
    protected += list((ROOT/'reports').glob('*.md'))
    for row in rows:
        protected += [ROOT/row[k] for k in ('lr', 'hr', 'sr')]
        protected += [RUN/f"labels/{row['id']}{ext}" for ext in ('.json', '.npz')]
    p = dict(created=now(), scope='Teacher diagnosis only, no training, no reserved test access',
             direct_ids=[r['id'] for r in rows], search_ids=[r['id'] for r in rows[:8]],
             subset_selection='First 8 of frozen dev manifest order, selected before new teacher scores',
             rates=RATES, grid_hr=256, smooth_sigma_hr=16, alphas=ALPHAS,
             soft_temperature=.02, search_actions=[0., .5, 1.],
             search='One seeded coordinate sweep, initial per-image GT-best scalar among five; incumbent always retained',
             order_seed=SEED, acceptance_epsilon=EPS,
             objective='Whole-image non-spatial LPIPS-Alex v0.1 interpolated in actual bpp at common target; no extrapolation',
             exact_acceptance='Every provisional improvement requires exhaustive integer Q=1..100 rates, re-bracketing and re-scoring; endpoints also exhaustive',
             shortlist='Current bracket +/-2 plus integer-Q bisection and neighbors. Rejected candidates may be missed; no global optimality claim',
             measured_audit='Nearest actual integer-Q JPEG, both target errors <=2% and pair rate gap <=2%; report separately from interpolation',
             methods=['five_uniform_scalars', 'soft_teacher', 'hard_teacher', 'soft_teacher_mean',
                      'existing_CNN', 'existing_predicted_uniform', 'joint_search_first8'],
             metrics='LPIPS primary only; this audit does not claim perceptual agreement or causal attribution beyond label pipeline',
             compute='CPU only; four workers, four torch threads each, two JPEG threads each; cached normalized HR features with standard LPIPS equivalence check',
             statistics='Source-paired descriptive bootstrap, 5000 draws, seed 20261109. Reused dev and GT-selected/search outputs, not independent inference',
             protected_sha256={str(q.relative_to(ROOT)):sha(q) for q in dict.fromkeys(protected)})
    save_json(PROTOCOL, p)
    return p


class CachedLPIPS:
    def __init__(self):
        self.model = lpips.LPIPS(net='alex', version='0.1', spatial=False).eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def set_gt(self, gt):
        self.gt = tensor(gt)[None]*2-1
        self.features = [lpips.normalize_tensor(x) for x in self.model.net(self.model.scaling_layer(self.gt))]

    @torch.inference_mode()
    def score(self, im):
        t = tensor(im)[None]*2-1
        outputs = self.model.net(self.model.scaling_layer(t))
        value = 0
        for k in range(self.model.L):
            d = (lpips.normalize_tensor(outputs[k])-self.features[k])**2
            value = value + self.model.lins[k](d).mean((2, 3), keepdim=True)
        v = float(value.item())
        assert math.isfinite(v)
        return v

    @torch.inference_mode()
    def check(self, im):
        cached = self.score(im)
        standard = self.model(tensor(im)[None]*2-1, self.gt).item()
        assert abs(cached-standard) <= 2e-7, (cached, standard)
        return dict(cached=cached, standard=standard, abs_difference=abs(cached-standard))


class Encodes:
    def __init__(self, im, saved_rates=None):
        self.im = im
        self.npx = im.width*im.height
        self.payloads = {}
        self.scores = {}
        self.rates = {int(q):float(v) for q,v in (saved_rates or {}).items()}
        self.exhaustive = len(self.rates) == 100

    def payload(self, q):
        q = int(q)
        if q not in self.payloads:
            payload = encode(self.im, q)
            actual = 8*len(payload)/self.npx
            if q in self.rates:
                assert actual == self.rates[q], (q, actual, self.rates[q])
            self.payloads[q] = payload
            self.rates[q] = actual
        return self.payloads[q]

    def rate(self, q):
        q = int(q)
        if q not in self.rates:
            self.payload(q)
        return self.rates[q]

    def scan(self):
        pending = [q for q in range(1, 101) if q not in self.rates]
        # Independent JPEG encodes; only parent thread mutates the cache.
        # PIL.Image.save mutates encoderinfo. Each thread must own its Image,
        # otherwise concurrent qualities can race and corrupt the rate curve.
        for q, payload in zip(pending, ENCODER.map(lambda q:encode(self.im.copy(),q), pending)):
            self.payloads[q] = payload
            self.rates[q] = 8*len(payload)/self.npx
        self.exhaustive = True

    def score(self, q):
        q = int(q)
        if q not in self.scores:
            with Image.open(io.BytesIO(self.payload(q))) as im:
                self.scores[q] = METRIC.score(im.convert('RGB'))
        return self.scores[q]

    def bracket(self, target):
        low = [q for q,v in self.rates.items() if v <= target]
        high = [q for q,v in self.rates.items() if v >= target]
        if not low or not high:
            return None
        lo = min(low, key=lambda q:(target-self.rates[q],q))
        hi = min(high, key=lambda q:(self.rates[q]-target,q))
        denom = self.rates[hi]-self.rates[lo]
        w = (target-self.rates[lo])/denom if denom else 0.
        return lo, hi, w

    def shortlist(self, target, previous):
        qs = {1,100}
        for q in previous[:2]:
            qs.update(max(1,min(100,int(q)+d)) for d in range(-2,3))
        lo, hi = 1,100
        while lo <= hi:
            mid = (lo+hi)//2
            self.rate(mid)
            qs.add(mid)
            if self.rates[mid] < target:
                lo = mid+1
            else:
                hi = mid-1
        qs.update(max(1,min(100,q)) for q in (lo-1,lo,lo+1,hi-1,hi,hi+1))
        for q in sorted(qs):
            self.rate(q)
        if not self.bracket(target):
            self.scan()

    def result(self, target, exhaustive=True):
        if exhaustive:
            self.scan()
        bracket = self.bracket(target)
        if bracket is None:
            return None
        lo,hi,w = bracket
        q = min(self.rates,key=lambda q:(abs(self.rates[q]-target),q))
        interpolated = (1-w)*self.score(lo)+w*self.score(hi)
        return dict(interp_lpips=interpolated, lpips=self.score(q), bpp=self.rates[q], quality=q,
                    relative_error=abs(self.rates[q]-target)/target, bracket=list(bracket),
                    bracket_bpp=[self.rates[lo],self.rates[hi]],
                    exhaustive=self.exhaustive, rate_monotonic=(all(self.rates[q] <= self.rates[q+1] for q in range(1,100)) if self.exhaustive else None))


def init_worker():
    global METRIC, ENCODER
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    METRIC = CachedLPIPS()
    ENCODER = cf.ThreadPoolExecutor(max_workers=2)


def artifact(folder, name, grid, curve, result, gt):
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/f'{name}_grid.npy',grid)
    amap = alpha_map(grid,gt.width,gt.height)
    Image.fromarray(np.rint(np.clip(amap,0,1)*255).astype(np.uint8)).save(folder/f'{name}_alpha.png')
    curve.im.save(folder/f'{name}_blend.png')
    (folder/f'{name}.jpg').write_bytes(curve.payload(result['quality']))
    save_json(folder/f'{name}.json',result)


def audit_source(row):
    dest=OUT/'sources'/f"{row['id']}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    start=time.time()
    lr,gt,b,s=assets(row)
    METRIC.set_gt(gt)
    checks=METRIC.check(b)
    metadata=json.loads((RUN/f"labels/{row['id']}.json").read_text())
    with np.load(RUN/f"labels/{row['id']}.npz") as z:
        costs=z['costs'];areas=z['areas'];assert z['valid'].all()
    curves={}
    for ai,a in enumerate(ALPHAS):
        saved=next(e['rates'] for e in metadata['encodes'] if e['alpha']==a and e['rates'] is not None)
        curves[ai]=Encodes(blend(b,s,a),saved)
    records=[];searches=[]
    protocol=json.loads(PROTOCOL.read_text())
    original=json.loads((RUN/'dev/best/metrics.json').read_text())
    replay=[]
    for ri,rate in enumerate(RATES):
        folder=OUT/'images'/row['id']/str(rate)
        uniform=[]
        for ai,a in enumerate(ALPHAS):
            result=curves[ai].result(rate)
            assert result is not None
            uniform.append((result['interp_lpips'],a,ai,result))
            records.append(dict(id=row['id'],target=rate,method=f'uniform_{a:g}',**result))
            method={0.:'B',1.:'S',(.5 if ri==0 else .75):'fixed'}.get(a)
            if method:
                old=next(x for x in original if x['id']==row['id'] and x['target']==rate and x['method']==method)
                replay.append(dict(target=rate,method=method,abs_interp_difference=abs(result['interp_lpips']-old['interp_lpips']),
                                   abs_measured_difference=abs(result['lpips']-old['lpips'])))
        best=min(uniform,key=lambda x:(x[0],x[1]))
        records.append(dict(id=row['id'],target=rate,method='best_uniform_gt',alpha=best[1],**best[3]))
        ps=torch.softmax(-(torch.from_numpy(costs[ri])-torch.from_numpy(costs[ri]).amin(0,keepdim=True))/.02,0).numpy()
        soft=(ps*np.array(ALPHAS,dtype=np.float32)[:,None,None]).sum(0)
        hard=np.asarray(ALPHAS,dtype=np.float32)[costs[ri].argmin(0)]
        softmean=float(alpha_map(soft,gt.width,gt.height).mean())
        grids=dict(soft_teacher=soft, hard_teacher=hard, soft_teacher_mean=np.full_like(soft,softmean))
        for method,grid in grids.items():
            curve=Encodes(blend(b,s,alpha_map(grid,gt.width,gt.height)))
            result=curve.result(rate);assert result is not None
            records.append(dict(id=row['id'],target=rate,method=method,alpha_mean=float(alpha_map(grid,gt.width,gt.height).mean()),**result))
            if row['id'] in protocol['search_ids']:
                artifact(folder,method,grid,curve,result,gt)
        if row['id'] in protocol['search_ids']:
            shape=soft.shape
            grid=np.full(shape,best[1],np.float32)
            incumbent=best[3]
            initial=incumbent.copy()
            order=list(range(grid.size))
            random.Random(SEED+int(row['id'])).shuffle(order)
            proposals=[];accepted=[]
            for index in order:
                py,px=np.unravel_index(index,shape)
                current=float(grid[py,px])
                winner=None
                for action in protocol['search_actions']:
                    if action==current:
                        continue
                    trial=grid.copy();trial[py,px]=action
                    curve=Encodes(blend(b,s,alpha_map(trial,gt.width,gt.height)))
                    curve.shortlist(rate,incumbent['bracket'])
                    quick=curve.result(rate,exhaustive=False)
                    entry=dict(cell=[int(py),int(px)],old=current,action=action,
                               quick_interp=quick['interp_lpips'] if quick else None,exact_audited=False)
                    if quick and quick['interp_lpips'] < incumbent['interp_lpips']-EPS:
                        exact=curve.result(rate,exhaustive=True)
                        entry.update(exact_audited=True,exact=exact)
                        if exact and exact['interp_lpips'] < incumbent['interp_lpips']-EPS:
                            if winner is None or (exact['interp_lpips'],action)<(winner[0]['interp_lpips'],winner[1]):
                                winner=(exact,action,trial)
                    proposals.append(entry)
                if winner:
                    result,action,grid=winner
                    accepted.append(dict(cell=[int(py),int(px)],old=current,new=action,
                                         improvement=incumbent['interp_lpips']-result['interp_lpips'],result=result))
                    incumbent=result
                if len(proposals)%20 < 3:
                    save_json(OUT/'progress'/f"{row['id']}_{ri}.json",dict(time=now(),id=row['id'],target=rate,
                              cells_total=grid.size,proposals=len(proposals),accepted=len(accepted),lpips=incumbent['interp_lpips']))
            curve=Encodes(blend(b,s,alpha_map(grid,gt.width,gt.height)))
            result=curve.result(rate)
            assert result and abs(result['interp_lpips']-incumbent['interp_lpips'])<2e-7, (row['id'],rate,result,incumbent)
            assert result['interp_lpips'] <= initial['interp_lpips']+2e-7
            artifact(folder,'joint_search',grid,curve,result,gt)
            records.append(dict(id=row['id'],target=rate,method='joint_search',**result))
            searches.append(dict(target=rate,initial_alpha=best[1],initial=initial,final=result,
                                 accepted=accepted,proposals=proposals))
            save_json(folder/'search_trace.json',searches[-1])
            print(f"SEARCH_DONE {row['id']} {rate} {initial['interp_lpips']:.6f}->{result['interp_lpips']:.6f} accepted={len(accepted)}",flush=True)
    output=dict(id=row['id'],finished=now(),seconds=time.time()-start,records=records,searches=searches,
                metric_equivalence=checks,cpu_gpu_replay=replay)
    save_json(dest,output)
    print(f"SOURCE_DONE {row['id']} seconds={time.time()-start:.1f}",flush=True)
    return output


def aggregate(results):
    records=[r for source in results for r in source['records']]
    save_json(OUT/'metrics.json',records)
    fields=sorted({k for r in records for k in r})
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    save_json(OUT/'completion.json',dict(time=now(),sources=len(results),search_sources=sum(bool(s['searches']) for s in results),
              max_cached_standard_difference=max(s['metric_equivalence']['abs_difference'] for s in results),
              max_cpu_gpu_interp_difference=max(r['abs_interp_difference'] for s in results for r in s['cpu_gpu_replay']),
              max_cpu_gpu_measured_difference=max(r['abs_measured_difference'] for s in results for r in s['cpu_gpu_replay'])))


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--freeze-only',action='store_true');p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=freeze()
    if args.freeze_only:
        print(json.dumps({k:v for k,v in protocol.items() if k!='protected_sha256'},ensure_ascii=False,indent=2));return
    assert sha(Path(__file__))==protocol['protected_sha256'][str(Path(__file__).relative_to(ROOT))]
    rows=[r for r in manifest() if r['id'] in protocol['direct_ids']]
    assert [r['id'] for r in rows]==protocol['direct_ids']
    if args.smoke:
        init_worker();audit_source(rows[0]);return
    # Long searches occupy the first workers; remaining direct audits follow.
    with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
        futures={pool.submit(audit_source,row):row['id'] for row in rows}
        results=[]
        try:
            for future in cf.as_completed(futures):
                results.append(future.result())
                save_json(OUT/'status.json',dict(time=now(),completed=len(results),total=len(rows),last_id=futures[future]))
        except BaseException:
            import traceback
            error=traceback.format_exc()
            print(error,flush=True)
            save_json(OUT/'failure.json',dict(time=now(),error=error))
            for process in pool._processes.values():
                process.terminate()
            raise
    results.sort(key=lambda s:protocol['direct_ids'].index(s['id']))
    aggregate(results)
    changed=[path for path,digest in protocol['protected_sha256'].items() if sha(ROOT/path)!=digest]
    assert not changed,changed
    save_json(OUT/'protected_verified.json',dict(time=now(),files=len(protocol['protected_sha256']),changed=changed))
    print('DIAGNOSTIC_COMPLETE',flush=True)


if __name__=='__main__':
    main()
