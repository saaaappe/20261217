"""Frozen original Step1 CNN at eight transmission budgets, CPU evaluation only.

Each rate gets a fresh predicted alpha map, full-image JPEG Q=1..100 rates,
and standard full-image LPIPS at actual rate brackets. No model selection.
"""
import argparse
import concurrent.futures as cf
import csv
import fcntl
import multiprocessing as mp
import os
import time
from PIL import features

from common import *
import diagnose_teacher as td

OUT=ROOT/'runs/step1_rd_v1'
PROTOCOL=ROOT/'configs/step1_rd_v1.json'
TARGETS=[.4541,.55,.65,.75,.85,.95,1.05,1.1334]
MODEL=None


def freeze():
    if PROTOCOL.exists():
        p=json.loads(PROTOCOL.read_text())
        assert p['targets_bpp']==TARGETS
        return p
    dev=[r for r in manifest() if r['split']=='dev']
    paths=[Path(__file__),ROOT/'scripts/common.py',ROOT/'scripts/diagnose_teacher.py',
           ROOT/'configs/manifest.json',ROOT/'configs/protocol.json',
           RUN/'checkpoints/best.pt',RUN/'dev/best/metrics.json']
    for r in dev:
        paths += [ROOT/r[k] for k in ['lr','hr','sr']]
        paths += [RUN/f"labels/{r['id']}.json"]
    p=dict(created=now(),scope='Original Step1 ODTSR vs ODTSR+CNN rate-distortion supplement; no training',
           targets_bpp=TARGETS,trained_budgets=RATES,source_ids=[r['id'] for r in dev],
           dataset='Frozen 80 development sources, 0001-0800; no independent test access',
           checkpoint='runs/step1/checkpoints/best.pt',checkpoint_epoch=10,
           method='Original RGB+budget CNN; no quantization-input or Transformer model substituted',
           inference='CPU float32 for every rate including original anchors. Fresh continuous log-bpp input, alpha-grid expectation, repeat and sigma16 Gaussian smoothing, original B+alpha*(S-B).',
           jpeg=dict(quality_scan='Every integer Q=1..100 for each CNN output',subsampling=0,optimize=False,progressive=False,
                     pillow=Image.__version__,libjpeg=features.version('jpg'),rate='Actual total file bytes *8 / HR pixels'),
           baseline='Frozen full ODTSR S, reused across all budgets. Original saved exhaustive S rate curves reused only after checking SR SHA256; every selected Q encoded again and bytes checked.',
           scoring='Standard full-image non-spatial LPIPS-Alex v0.1, RGB[-1,1], float32 CPU; normalized GT features cached and compared against direct standard call per source',
           matching='Nearest integer Q by actual rate, ties lower Q, no LPIPS-based Q selection. Separate common-target piecewise-linear LPIPS interpolation in actual bpp; no extrapolation.',
           aggregation='Equal source weights on the common feasible intersection across both methods and every budget; per-rate feasibility and strict measured pair counts also reported.',
           strict_measured='Both target errors <=2% and method-pair rate gap <=2% of target',
           bootstrap=dict(draws=5000,seed=20261116,unit='paired source',interpretation='Pointwise descriptive dev intervals, no correction for training selection or multiple rates'),
           endpoint_check='Compare CPU inference alpha and LPIPS against saved original GPU evaluation. Original table retained; backend differences reported, never force-match anchors.',
           compute='CPU only, 4 worker processes, 4 torch threads and 2 independent-image JPEG encoding threads each',
           protected_sha256={str(path.relative_to(ROOT)):sha(path) for path in dict.fromkeys(paths)})
    save_json(PROTOCOL,p)
    return p


def init_worker():
    global MODEL
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    td.init_worker()
    MODEL=Controller().eval()
    state=torch.load(RUN/'checkpoints/best.pt',map_location='cpu',weights_only=False)
    assert state['epoch']==10
    MODEL.load_state_dict(state['model']);MODEL.requires_grad_(False)


def write_csv(path,data):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)


@torch.inference_mode()
def evaluate_source(row):
    begin=time.time()
    dest=OUT/f"sources/{row['id']}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    lr,gt,b,s=assets(row)
    lr_t=tensor(lr)[None]
    td.METRIC.set_gt(gt)
    equivalence=td.METRIC.check(s)
    metadata=json.loads((RUN/f"labels/{row['id']}.json").read_text())
    assert sha(ROOT/row['sr'])==metadata['sr_sha256']
    saved=next(e['rates'] for e in metadata['encodes'] if e['alpha']==1. and e['rates'] is not None)
    baseline=td.Encodes(s,saved)
    original=[r for r in json.loads((RUN/'dev/best/metrics.json').read_text()) if r['id']==row['id']]
    old={(r['target'],r['method']):r for r in original}
    records=[];anchors=[]
    for rate in TARGETS:
        _,alpha=MODEL(lr_t,rate)
        grid=alpha[0].numpy()
        assert np.isfinite(grid).all() and 0<=grid.min()<=grid.max()<=1
        full=alpha_map(grid,gt.width,gt.height)
        candidate=td.Encodes(blend(b,s,full))
        for method,curve in [('ODTSR',baseline),('ODTSR+CNN',candidate)]:
            result=curve.result(rate)
            if result is None:
                q=min(curve.rates,key=lambda q:(abs(curve.rates[q]-rate),q))
                result=dict(interp_lpips=None,lpips=curve.score(q),bpp=curve.rates[q],quality=q,
                            relative_error=abs(curve.rates[q]-rate)/rate,bracket=None,bracket_bpp=None,
                            exhaustive=True,rate_monotonic=all(curve.rates[q]<=curve.rates[q+1] for q in range(1,100)))
            records.append(dict(id=row['id'],target=rate,method=method,trained_budget=rate in RATES,**result))
            assert abs(8*len(curve.payload(result['quality']))/(gt.width*gt.height)-result['bpp'])<1e-12
            if rate in RATES:
                ref=old[rate,'S' if method=='ODTSR' else 'controller']
                anchors.append(dict(id=row['id'],target=rate,method=method,
                          old_interp_lpips=ref['interp_lpips'],new_interp_lpips=result['interp_lpips'],
                          absolute_interp_difference=abs(result['interp_lpips']-ref['interp_lpips']) if result['interp_lpips'] is not None else None,
                          old_q=ref['quality'],new_q=result['quality']))
        records[-1]['alpha_mean']=float(full.mean())
        records[-2]['alpha_mean']=1.
        (OUT/f"grids/{row['id']}").mkdir(parents=True,exist_ok=True)
        np.save(OUT/f"grids/{row['id']}/{rate}.npy",grid)
        save_json(OUT/f"curves/{row['id']}_{rate}.json",candidate.rates)
        if rate in RATES:
            old_grid=np.load(RUN/f"dev/best/images/{row['id']}/{rate}/alpha_grid.npy")
            anchors[-1]['max_abs_alpha_difference']=float(np.abs(grid-old_grid).max())
        save_json(OUT/f"progress/{row['id']}.json",dict(time=now(),budgets_complete=TARGETS.index(rate)+1,total_budgets=len(TARGETS)))
    data=dict(id=row['id'],time=now(),seconds=time.time()-begin,standard_equivalence=equivalence,
              baseline_sr_sha256=metadata['sr_sha256'],records=records,anchors=anchors)
    save_json(dest,data)
    print(f"RD_SOURCE_COMPLETE {row['id']} seconds={data['seconds']:.1f}",flush=True)
    return data


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--freeze-only',action='store_true')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=freeze()
    for p,expected in protocol['protected_sha256'].items():
        assert sha(ROOT/p)==expected,f'Changed protected input: {p}'
    if args.freeze_only:
        print('RD protocol frozen',PROTOCOL);return
    lock=(OUT/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=[r for r in manifest() if r['split']=='dev']
    assert [r['id'] for r in rows]==protocol['source_ids'] and len(rows)==80
    if args.smoke:
        init_worker();evaluate_source(rows[0]);return
    results=[]
    try:
        pending=[]
        for row in rows:
            dest=OUT/f"sources/{row['id']}.json"
            if dest.exists():results.append(json.loads(dest.read_text()))
            else:pending.append(row)
        save_json(OUT/'status.json',dict(time=now(),stage='evaluating',complete=len(results),total=80))
        with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
            futures={pool.submit(evaluate_source,row):row['id'] for row in pending}
            for future in cf.as_completed(futures):
                results.append(future.result())
                save_json(OUT/'status.json',dict(time=now(),stage='evaluating',complete=len(results),total=80,last_id=futures[future]))
        results.sort(key=lambda r:protocol['source_ids'].index(r['id']))
        records=[record for result in results for record in result['records']]
        assert len(records)==80*len(TARGETS)*2
        assert len({(r['id'],r['target'],r['method']) for r in records})==len(records)
        assert all(r['exhaustive'] and math.isfinite(r['lpips']) for r in records)
        save_json(OUT/'metrics.json',records);write_csv(OUT/'metrics.csv',records)
        anchors=[x for result in results for x in result['anchors']]
        save_json(OUT/'anchor_replay.json',anchors)
        changed=[p for p,expected in protocol['protected_sha256'].items() if sha(ROOT/p)!=expected]
        assert not changed,changed
        save_json(OUT/'completion.json',dict(time=now(),sources=80,records=len(records),targets=TARGETS,
                  standard_equivalence_max=max(x['standard_equivalence']['abs_difference'] for x in results),
                  protected_inputs_verified=len(protocol['protected_sha256']),changed=[],
                  source_seconds_sum=sum(x['seconds'] for x in results)))
        save_json(OUT/'status.json',dict(time=now(),stage='evaluation_complete',complete=80,total=80))
        print('RD_EVALUATION_COMPLETE',flush=True)
    except BaseException as exc:
        save_json(OUT/'status.json',dict(time=now(),stage='failed',error=str(exc)))
        raise


if __name__=='__main__':
    main()
