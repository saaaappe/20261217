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
import quant_input_ablation as qa

OUT=ROOT/'runs/quant_rd_v1'
PROTOCOL=ROOT/'configs/quant_rd_v1.json'
TARGETS=[.4541,.55,.65,.75,.85,.95,1.05,1.1334]
MODEL=None
SCALER=None


def freeze():
    if PROTOCOL.exists():
        p=json.loads(PROTOCOL.read_text())
        assert p['targets_bpp']==TARGETS
        return p
    dev=[r for r in manifest() if r['split']=='dev']
    paths=[Path(__file__),ROOT/'scripts/common.py',ROOT/'scripts/diagnose_teacher.py',
           ROOT/'configs/manifest.json',ROOT/'configs/protocol.json',
           qa.OUT/'rgb_budget_quant/best.pt',qa.OUT/'rgb_budget_quant/dev/epoch_014/metrics.json',qa.OUT/'scaler.json',qa.PROTOCOL,ROOT/'scripts/quant_input_ablation.py',ROOT/'runs/step1_rd_v1/metrics.json']
    for r in dev:
        paths += [ROOT/r[k] for k in ['lr','hr','sr']]
        paths += [RUN/f"labels/{r['id']}.json",qa.OUT/f"features/{r['id']}.npz"]
    p=dict(created=now(),scope='Quant-input epoch14 ODTSR vs ODTSR+CNN+Quant; no training',
           targets_bpp=TARGETS,trained_budgets=RATES,source_ids=[r['id'] for r in dev],
           dataset='Frozen 80 development sources, 0001-0800; no independent test access',
           checkpoint='runs/quant_input_ablation_v1/rgb_budget_quant/best.pt',checkpoint_epoch=14,
           method='RGB+budget+8 quant-response inputs; unchanged train-only scaler',
           inference='CPU float32 for every rate including original anchors. Recompute B-only proxy Q and quant features at each target; original train-only scaler. Fresh log-bpp input, alpha-grid expectation, repeat and sigma16 Gaussian smoothing, original B+alpha*(S-B).',
           jpeg=dict(quality_scan='Every integer Q=1..100 for each CNN output',subsampling=0,optimize=False,progressive=False,
                     pillow=Image.__version__,libjpeg=features.version('jpg'),rate='Actual total file bytes *8 / HR pixels'),
           baseline='Frozen full ODTSR S, reused across all budgets. Original saved exhaustive S rate curves reused only after checking SR SHA256; every selected Q encoded again and bytes checked.',
           scoring='Standard full-image non-spatial LPIPS-Alex v0.1, RGB[-1,1], float32 CPU; normalized GT features cached and compared against direct standard call per source',
           matching='Nearest integer Q by actual rate, ties lower Q, no LPIPS-based Q selection. Separate common-target piecewise-linear LPIPS interpolation in actual bpp; no extrapolation.',
           aggregation='Equal source weights on the common feasible intersection across both methods and every budget; per-rate feasibility and strict measured pair counts also reported.',
           strict_measured='Both target errors <=2% and method-pair rate gap <=2% of target',
           bootstrap=dict(draws=5000,seed=20261116,unit='paired source',interpretation='Pointwise descriptive dev intervals, no correction for training selection or multiple rates'),
           endpoint_check='Replay trained-budget quant CPU evaluation; LPIPS tolerance 2e-6; exact raw feature equality',
           compute='CPU only, 8 worker processes, 4 torch threads and 2 independent-image JPEG encoding threads each',
           protected_sha256={str(path.relative_to(ROOT)):sha(path) for path in dict.fromkeys(paths)})
    save_json(PROTOCOL,p)
    return p


def init_worker():
    global MODEL, SCALER
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    td.init_worker()
    MODEL=qa.QuantController().eval()
    SCALER=qa.load_scaler()
    state=torch.load(qa.OUT/'rgb_budget_quant/best.pt',map_location='cpu',weights_only=False)
    assert state['epoch']==14
    assert state['scaler_sha256']==sha(qa.OUT/'scaler.json')
    assert state['protocol_sha256']==sha(qa.PROTOCOL)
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
    original=[r for r in json.loads((qa.OUT/'rgb_budget_quant/dev/epoch_014/metrics.json').read_text()) if r['id']==row['id']]
    old={(r['target'],r['method']):r for r in original}
    base_rates=next(e['rates'] for e in metadata['encodes'] if e['alpha']==0 and e['rates'] is not None)
    base_rates={int(q):float(v) for q,v in base_rates.items()}
    qs=[min(base_rates,key=lambda q:(abs(base_rates[q]-rate),q)) for rate in TARGETS]
    for q in set(qs):
        assert 8*len(encode(b,q))/(gt.width*gt.height)==base_rates[q]
    raw_features=qa.quant_features(lr,qs)
    features=torch.from_numpy(np.clip((raw_features-SCALER[0])/SCALER[1],-5,5))
    with np.load(qa.OUT/f"features/{row['id']}.npz") as old_features:
        for ri,rate in enumerate(RATES):
            assert np.array_equal(raw_features[TARGETS.index(rate)],old_features['features'][ri])
    save_json(OUT/f"features/{row['id']}_proxy.json",dict(qs=qs,targets=TARGETS,source='LR bicubic B-only actual JPEG rates'))
    np.savez_compressed(OUT/f"features/{row['id']}.npz",raw=raw_features,proxy_q_b=np.array(qs))
    baseline_old={r['target']:r for r in json.loads((ROOT/f"runs/step1_rd_v1/sources/{row['id']}.json").read_text())['records'] if r['method']=='ODTSR'}
    records=[];anchors=[]
    for ri,rate in enumerate(TARGETS):
        _,alpha=MODEL(lr_t,rate,features[ri][None],True)
        grid=alpha[0].numpy()
        assert np.isfinite(grid).all() and 0<=grid.min()<=grid.max()<=1
        full=alpha_map(grid,gt.width,gt.height)
        candidate=td.Encodes(blend(b,s,full))
        for method,curve in [('ODTSR',baseline),('ODTSR+CNN+Quant',candidate)]:
            result=({k:v for k,v in baseline_old[rate].items() if k not in ('id','target','method','trained_budget','alpha_mean')} if method=='ODTSR' else curve.result(rate))
            if result is None:
                q=min(curve.rates,key=lambda q:(abs(curve.rates[q]-rate),q))
                result=dict(interp_lpips=None,lpips=curve.score(q),bpp=curve.rates[q],quality=q,
                            relative_error=abs(curve.rates[q]-rate)/rate,bracket=None,bracket_bpp=None,
                            exhaustive=True,rate_monotonic=all(curve.rates[q]<=curve.rates[q+1] for q in range(1,100)))
            records.append(dict(id=row['id'],target=rate,method=method,trained_budget=rate in RATES,**result))
            assert abs(8*len(curve.payload(result['quality']))/(gt.width*gt.height)-result['bpp'])<1e-12
            if rate in RATES and method!='ODTSR':
                ref=old[rate,'regional']
                anchors.append(dict(id=row['id'],target=rate,method=method,
                          old_interp_lpips=ref['interp_lpips'],new_interp_lpips=result['interp_lpips'],
                          absolute_interp_difference=abs(result['interp_lpips']-ref['interp_lpips']) if result['interp_lpips'] is not None else None,
                          old_q=ref['quality'],new_q=result['quality']))
                assert anchors[-1]['absolute_interp_difference']<2e-6
        records[-1]['alpha_mean']=float(full.mean())
        records[-2]['alpha_mean']=1.
        (OUT/f"grids/{row['id']}").mkdir(parents=True,exist_ok=True)
        np.save(OUT/f"grids/{row['id']}/{rate}.npy",grid)
        save_json(OUT/f"curves/{row['id']}_{rate}.json",candidate.rates)
        if rate in RATES:
            anchors[-1]['features_recomputed_exactly']=True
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
        with cf.ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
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
