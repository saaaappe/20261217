"""CPU-only frozen-checkpoint fit and output-quality diagnosis.

All 720 train / 80 dev sources: soft-label entropy, CE/KL, alpha errors and
spatial fit at epochs 10 and 30. Fixed first 16 per split: actual whole-image
JPEG/LPIPS, no retraining, no reserved-test access.
"""
import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import diagnose_teacher as teacher_diag
from common import ROOT, RUN, RATES, ALPHAS, Controller, alpha_map, assets, blend, rgb, tensor, manifest, now, save_json, sha

OUT=ROOT/'runs/student_fit_diagnostic_v1'
PROTOCOL=ROOT/'configs/student_fit_diagnostic_v1.json'
MODELS={}
PRIOR=None


def freeze():
    if PROTOCOL.exists():return json.loads(PROTOCOL.read_text())
    rows=manifest();train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev']
    assert len(train)==720 and len(dev)==80
    protected=[ROOT/'configs/manifest.json',ROOT/'configs/protocol.json',RUN/'checkpoints/best.pt',RUN/'checkpoints/latest.pt',
               ROOT/'scripts/common.py',ROOT/'scripts/train.py',ROOT/'scripts/labels.py',Path(__file__),ROOT/'scripts/diagnose_teacher.py']
    quality_ids=[r['id'] for r in train[:16]+dev[:16]]
    for row in rows:
        protected += [ROOT/row['lr'],RUN/f"labels/{row['id']}.npz"]
        if row['id'] in quality_ids:protected += [ROOT/row['hr'],ROOT/row['sr'],RUN/f"labels/{row['id']}.json"]
    p=dict(created=now(),scope='Frozen model evaluation only; no retraining, no reserved test access',
           train_ids=[r['id'] for r in train],dev_ids=[r['id'] for r in dev],quality_train_ids=[r['id'] for r in train[:16]],
           quality_dev_ids=[r['id'] for r in dev[:16]],subset_selection='First16 in each frozen split, chosen before new fit results',
           checkpoints=dict(best='runs/step1/checkpoints/best.pt',latest='runs/step1/checkpoints/latest.pt'),
           budgets=RATES,alphas=ALPHAS,temperature=.02,aggregation='Area weighted inside source, source-equal within split and rate',
           metrics=['teacher_entropy','cross_entropy','KL(target||prediction)','alpha_MAE','alpha_RMSE','mean_alpha_bias',
                    'centered_alpha_RMSE','weighted_spatial_correlation','prediction_spatial_std','teacher_spatial_std','TV','soft_CE_plus_.01TV'],
           prior='Per-budget mean teacher probability, estimated on 720 training sources only, source-equal and area weighted',
           quality='Whole-image standard LPIPS-Alex v0.1, exact Q=1..100 real-JPEG rates and common-bpp interpolation; also nearest-Q measured scores',
           quality_methods=['fixed_alpha','teacher_soft','teacher_mean','best_epoch10','best_epoch10_mean','latest_epoch30','latest_epoch30_mean'],
           cpu='4 processes,4 torch threads,2 independent-image JPEG threads each; all comparisons CPU',
           protected_sha256={str(q.relative_to(ROOT)):sha(q) for q in dict.fromkeys(protected)})
    OUT.mkdir(parents=True,exist_ok=True);save_json(PROTOCOL,p)
    return p


def make_prior(protocol):
    sums=np.zeros((2,5),np.float64)
    for ident in protocol['train_ids']:
        with np.load(RUN/f'labels/{ident}.npz') as z:
            c=torch.from_numpy(z['costs']);area=z['areas'].astype(np.float64)
        p=torch.softmax(-(c-c.amin(1,keepdim=True))/.02,1).numpy()
        sums+=(p*area[None,None]).sum((2,3))/area.sum()
    prior=sums/len(protocol['train_ids']);prior/=prior.sum(1,keepdims=True)
    save_json(OUT/'training_prior.json',dict(time=now(),probabilities=prior.tolist(),training_sources=len(protocol['train_ids'])))
    return prior


def init_worker():
    global PRIOR
    teacher_diag.init_worker()
    p=json.loads(PROTOCOL.read_text())
    PRIOR=np.array(json.loads((OUT/'training_prior.json').read_text())['probabilities'],np.float64)
    for name,path in p['checkpoints'].items():
        state=torch.load(ROOT/path,map_location='cpu',weights_only=False)
        assert state['protocol_sha256']==sha(ROOT/'configs/protocol.json')
        model=Controller().eval();model.load_state_dict(state['model']);model.requires_grad_(False)
        MODELS[name]=(model,int(state['epoch']))


def fit_metrics(prob,target,cost,area):
    w=area.astype(np.float64);w=w/w.sum()
    p=prob.astype(np.float64);t=target.astype(np.float64)
    # Retain original float32 teacher probabilities; tiny normalization error is
    # audited, not used to change the actual training target.
    ce=float((-(t*np.log(np.clip(p,1e-30,None))).sum(0)*w).sum())
    h=float((-(t*np.log(np.clip(t,1e-30,None))).sum(0)*w).sum())
    alpha=(p*np.array(ALPHAS)[:,None,None]).sum(0)
    teacher=(t*np.array(ALPHAS)[:,None,None]).sum(0)
    pa=float((alpha*w).sum());ta=float((teacher*w).sum())
    pc=alpha-pa;tc=teacher-ta
    pv=float((pc*pc*w).sum());tv=float((tc*tc*w).sum())
    corr=float((pc*tc*w).sum()/math.sqrt(pv*tv)) if pv>1e-12 and tv>1e-12 else None
    variation=0.
    if alpha.shape[1]>1:variation+=float(np.abs(np.diff(alpha,axis=1)).mean())
    if alpha.shape[0]>1:variation+=float(np.abs(np.diff(alpha,axis=0)).mean())
    return dict(teacher_entropy=h,cross_entropy=ce,kl=ce-h,alpha_mae=float((np.abs(alpha-teacher)*w).sum()),
                alpha_mse=float(((alpha-teacher)**2*w).sum()),alpha_rmse=math.sqrt(float(((alpha-teacher)**2*w).sum())),
                mean_alpha=pa,teacher_mean_alpha=ta,mean_alpha_bias=pa-ta,centered_alpha_mse=float(((pc-tc)**2*w).sum()),
                centered_alpha_rmse=math.sqrt(float(((pc-tc)**2*w).sum())),spatial_correlation=corr,
                predicted_spatial_std=math.sqrt(pv),teacher_spatial_std=math.sqrt(tv),tv=variation,loss=ce+.01*variation,
                proxy_expected_cost=float(((p*cost).sum(0)*w).sum()),teacher_probability_sum_max_error=float(np.abs(t.sum(0)-1).max()))


@torch.inference_mode()
def source(row):
    dest=OUT/'sources'/f"{row['id']}.json"
    if dest.exists():return json.loads(dest.read_text())
    start=time.time();lr=rgb(ROOT/row['lr']);x=tensor(lr)[None]
    with np.load(RUN/f"labels/{row['id']}.npz") as z:
        costs=z['costs'];areas=z['areas'];assert z['valid'].all()
    p=json.loads(PROTOCOL.read_text());quality=row['id'] in p['quality_train_ids']+p['quality_dev_ids']
    targets=torch.softmax(-(torch.from_numpy(costs)-torch.from_numpy(costs).amin(1,keepdim=True))/.02,1).numpy()
    fits=[];quality_results=[];grids={};probabilities={};replay=[]
    for ri,rate in enumerate(RATES):
        for name,(model,epoch) in MODELS.items():
            logits,alpha=model(x,rate);prob=logits.softmax(1)[0].numpy()
            assert prob.shape==targets[ri].shape
            fits.append(dict(id=row['id'],split=row['split'],target=rate,model=name,epoch=epoch,
                             **fit_metrics(prob,targets[ri],costs[ri],areas)))
            grids[name,ri]=alpha[0].numpy();probabilities[name,ri]=prob
            if row['split']=='dev' and name=='best':
                saved=RUN/f"dev/best/images/{row['id']}/{rate}/alpha_grid.npy"
                replay.append(dict(target=rate,max_alpha_difference=float(np.abs(grids[name,ri]-np.load(saved)).max())))
        prior=np.broadcast_to(PRIOR[ri,:,None,None],targets[ri].shape)
        fits.append(dict(id=row['id'],split=row['split'],target=rate,model='train_prior',epoch=None,
                         **fit_metrics(prior,targets[ri],costs[ri],areas)))
    OUT.joinpath('predictions').mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/f"predictions/{row['id']}.npz",best=np.stack([probabilities['best',ri] for ri in range(2)]),
                        latest=np.stack([probabilities['latest',ri] for ri in range(2)]))
    if quality:
        _,gt,b,s=assets(row);teacher_diag.METRIC.set_gt(gt)
        metric_check=teacher_diag.METRIC.check(b)
        metadata=json.loads((RUN/f"labels/{row['id']}.json").read_text())
        for ri,rate in enumerate(RATES):
            soft=(targets[ri]*np.array(ALPHAS,np.float32)[:,None,None]).sum(0)
            amap=alpha_map(soft,gt.width,gt.height)
            images=dict(teacher_soft=blend(b,s,amap),teacher_mean=blend(b,s,float(amap.mean())))
            fixed=[.5,.75][ri]
            images['fixed_alpha']=blend(b,s,fixed)
            for name in ('best','latest'):
                current=alpha_map(grids[name,ri],gt.width,gt.height)
                images[name]=blend(b,s,current);images[name+'_mean']=blend(b,s,float(current.mean()))
            for name,im in images.items():
                saved=None
                if name=='fixed_alpha':saved=next(r['rates'] for r in metadata['encodes'] if r['alpha']==fixed and r['rates'] is not None)
                enc=teacher_diag.Encodes(im,saved)
                result=enc.result(rate);assert result is not None
                quality_results.append(dict(id=row['id'],split=row['split'],target=rate,method=name,**result))
    else:metric_check=None
    result=dict(id=row['id'],split=row['split'],finished=now(),seconds=time.time()-start,fit=fits,
                quality=quality_results,cpu_original_alpha_replay=replay,metric_check=metric_check)
    save_json(dest,result)
    print(f"FIT_SOURCE {row['id']} {row['split']} quality={quality} seconds={time.time()-start:.2f}",flush=True)
    return result


def main():
    a=argparse.ArgumentParser();a.add_argument('--freeze-only',action='store_true');a.add_argument('--workers',type=int,default=4);args=a.parse_args()
    torch.set_num_threads(4)
    p=freeze()
    if args.freeze_only:
        print(json.dumps({k:v for k,v in p.items() if k!='protected_sha256'},ensure_ascii=False,indent=2));return
    assert sha(Path(__file__))==p['protected_sha256'][str(Path(__file__).relative_to(ROOT))]
    make_prior(p)
    rows=manifest()
    with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
        futures={pool.submit(source,row):row['id'] for row in rows};results=[]
        try:
            for future in cf.as_completed(futures):
                results.append(future.result());save_json(OUT/'status.json',dict(time=now(),completed=len(results),total=800,last_id=futures[future]))
        except BaseException:
            import traceback
            error=traceback.format_exc();print(error,flush=True);save_json(OUT/'failure.json',dict(time=now(),error=error))
            for process in pool._processes.values():process.terminate()
            raise
    fit=[r for s in results for r in s['fit']];quality=[r for s in results for r in s['quality']]
    save_json(OUT/'fit_metrics.json',fit);save_json(OUT/'quality_metrics.json',quality)
    changed=[path for path,digest in p['protected_sha256'].items() if sha(ROOT/path)!=digest]
    assert not changed,changed
    save_json(OUT/'completion.json',dict(time=now(),sources=len(results),fit_records=len(fit),quality_records=len(quality),
              protected_files=len(p['protected_sha256']),changed=changed,
              max_alpha_cpu_original_difference=max(r['max_alpha_difference'] for s in results for r in s['cpu_original_alpha_replay']),
              max_cached_standard_lpips_difference=max(s['metric_check']['abs_difference'] for s in results if s['metric_check'])))
    print('FIT_DIAGNOSTIC_COMPLETE',flush=True)


if __name__=='__main__':main()
