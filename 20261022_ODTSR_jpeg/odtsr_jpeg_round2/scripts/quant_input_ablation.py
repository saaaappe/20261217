"""Matched FP32 CPU input ablation, frozen original teachers and source split.

Both arms use identical 12-channel architectures and initial weights. The RGB
arm supplies zero quantization channels; the quant arm supplies eight LR-only
luminance quantization-response maps. No SR training or reserved test access.
"""
import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn, idctn
from torch import nn
from torch.nn import functional as F

import diagnose_teacher as td
from common import ROOT,RUN,RATES,ALPHAS,Controller,alpha_map,assets,blend,encode,manifest,now,objective,rgb,save_json,sha,tensor

OUT=ROOT/'runs/quant_input_ablation_v1'
PROTOCOL=ROOT/'configs/quant_input_ablation_v1.json'
SEED=20261106
CHANNELS=['Y_log_amplitude','Y_zero_AC_energy_fraction','Y_boundary_distance','Y_boundary_near_fraction',
          'Y_log_quant_MSE_low','Y_log_quant_MSE_mid','Y_log_quant_MSE_high','Y_AC_energy_valid']
FREQ=np.add.outer(np.arange(8),np.arange(8));AC=FREQ>0
BANDS=[(FREQ>0)&(FREQ<=3),(FREQ>=4)&(FREQ<=7),FREQ>=8]
VAL_MODEL=None
SCALER=None
VAL_ARM=None


def freeze():
    if PROTOCOL.exists():return json.loads(PROTOCOL.read_text())
    rows=manifest();assert sum(r['split']=='train' for r in rows)==720
    files=[ROOT/'configs/manifest.json',ROOT/'configs/protocol.json',ROOT/'scripts/common.py',ROOT/'scripts/train.py',
           ROOT/'scripts/diagnose_teacher.py',ROOT/'scripts/diagnose_student_fit.py',Path(__file__),RUN/'checkpoints/best.pt',RUN/'checkpoints/latest.pt',
           ROOT/'runs/teacher_diagnostic_v1/metrics.json']
    for r in rows:
        files += [ROOT/r['lr'],RUN/f"labels/{r['id']}.npz",RUN/f"labels/{r['id']}.json"]
        if r['split']=='dev':files += [ROOT/r['hr'],ROOT/r['sr']]
    p=dict(created=now(),scope='Quantization-response INPUT ablation only; original surrogate teachers unchanged',
           split='Frozen original720 train /80 dev; all DIV2K-valid reserved sources excluded',seed=SEED,
           arms=['rgb_budget','rgb_budget_quant'],device='CPU',dtype='float32, no autocast or reduced precision',
           comparability='Fresh matched baseline and treatment, identical initialization/architecture/data order and optimizer; original GPU model contextual only',
           channels=CHANNELS,feature_grid_hr=256,feature_input='Pillow bicubic4 from LR only; float orthonormal DCT of Pillow YCbCr luminance',
           proxy_q='Nearest actual B-only JPEG bpp among integer Q1..100, tie smaller Q; frozen B curves reused and selected encoded bytes checked; inference can regenerate B curve from LR',
           boundary='Pad luminance right/bottom by edge replication to complete8x8 DCT blocks, retain partial256HR cells',
           quantizer='sign(c/T)*floor(abs(c/T)+.5), actual Pillow luminance quantization table; a floating response proxy, not exact integer JPEG coefficients',
           validity='zero-energy ratio set0 when mean AC coefficient energy<0.25^2 DN^2; separate validity flag; no undefined ratio encoded as evidence',
           scaling='Fit per-channel area-weighted mean/std on720 train only, equal source/budget weights; std floor0.05, clip standardized maps to[-5,5]',
           architecture='Original6 stride2 conv CNN, first conv expanded from4 to12 channels; both arms identical, RGB arm masks last8 inputs to0',
           teacher='Original five uniform-alpha spatial costs, temperature.02, soft CE +.01TV, unchanged',
           optimizer='AdamW lr2e-4,weight_decay1e-4,accum8,clip1,cosineTmax30, same source-budget order per epoch',
           max_epochs=30,validate_every=2,early_stop_patience_checks=3,min_delta=1e-4,
           selection='Mean whole-image actual-JPEG LPIPS interpolated at target bpp over all80 dev, equal source/rate weighting; missing brackets score1, count explicitly',
           comparisons=['matched RGB regional','matched quant regional','each arm spatial-mean alpha','fixed .5/.75','original ODTSR'],
           inference='Quant inputs derived before generation; original cached full SR still blended, no compute skipping claim',
           runtime='CPU train8threads, validation4processes*4torch threads+2 independent-image JPEG threads',
           gpu_query='All8 GPU devices occupied at authorization; CPU float32 matched-pair design avoids mixed-backend causal comparison',
           protected_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(files)})
    OUT.mkdir(parents=True,exist_ok=True);save_json(PROTOCOL,p);return p


def qtable(q):
    with Image.open(io.BytesIO(encode(Image.new('RGB',(8,8)),q))) as im:
        return np.array(im.quantization[0],np.float64).reshape(8,8)


def quant_features(lr,qs):
    b=lr.resize((lr.width*4,lr.height*4),Image.Resampling.BICUBIC)
    y=np.asarray(b.convert('YCbCr'),np.float64)[:,:,0]-128
    h,w=y.shape;y=np.pad(y,((0,(-h)%8),(0,(-w)%8)),mode='edge')
    blocks=y.reshape(y.shape[0]//8,8,y.shape[1]//8,8).transpose(0,2,1,3)
    coeff=dctn(blocks,type=2,norm='ortho',axes=(-2,-1))
    gh,gw=math.ceil(h/256),math.ceil(w/256)
    result=np.empty((len(qs),len(CHANNELS),gh,gw),np.float32)
    for ri,q in enumerate(qs):
        table=qtable(int(q))
        for gy in range(gh):
            for gx in range(gw):
                c=coeff[gy*32:min((gy+1)*32,coeff.shape[0]),gx*32:min((gx+1)*32,coeff.shape[1])]
                n=c/table;z=np.sign(n)*np.floor(np.abs(n)+.5);err=(c-z*table)**2
                ac=c[...,AC];a=n[...,AC];quant=z[...,AC]
                energy=float(np.mean(ac*ac));valid=energy>=.25**2
                zero=float(np.sum(ac*ac*(quant==0))/np.sum(ac*ac)) if valid else 0.
                dist=.5-np.abs(a-np.rint(a))
                values=[np.log1p(np.abs(a)).mean(),zero,dist.mean(),(dist<.1).mean()]
                values += [np.log1p(np.mean(err[...,mask])) for mask in BANDS]
                values += [float(valid)]
                result[ri,:,gy,gx]=values
    assert np.isfinite(result).all()
    return result


def prepare_one(row):
    dest=OUT/f"features/{row['id']}.npz"
    if dest.exists():return row['id']
    lr=rgb(ROOT/row['lr']);b=lr.resize((lr.width*4,lr.height*4),Image.Resampling.BICUBIC)
    # Only alpha=0 B-side rates are extracted; no GT/SR/cost/Q_S fields feed features.
    meta=json.loads((RUN/f"labels/{row['id']}.json").read_text())
    entry=next(r for r in meta['encodes'] if r['alpha']==0 and r['rates'] is not None)
    rates={int(q):float(v) for q,v in entry['rates'].items()}
    qs=[min(rates,key=lambda q:(abs(rates[q]-r),q)) for r in RATES]
    for q in set(qs):assert 8*len(encode(b,q))/(b.width*b.height)==rates[q]
    feat=quant_features(lr,qs)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,features=feat,proxy_q_b=qs,proxy_bpp_b=[rates[q] for q in qs])
    dest.with_suffix('.tmp').replace(dest)
    return row['id']


def prepare():
    p=freeze();torch.set_num_threads(4)
    sanity=OUT/'feature_sanity.json'
    if not sanity.exists():
        a=np.random.default_rng(SEED).normal(size=(2,3,8,8))
        assert np.max(np.abs(idctn(dctn(a,norm='ortho',axes=(-2,-1)),norm='ortho',axes=(-2,-1))-a))<1e-10
        flat=quant_features(Image.new('RGB',(67,65),(128,128,128)),[20,80])
        assert flat.shape==(2,8,2,2) and not flat[:,7].any() and np.isfinite(flat).all()
        row=manifest()[0];lr=rgb(ROOT/row['lr']);b=lr.resize((lr.width*4,lr.height*4),Image.Resampling.BICUBIC)
        meta=json.loads((RUN/f"labels/{row['id']}.json").read_text())
        old=next(r['rates'] for r in meta['encodes'] if r['alpha']==0 and r['rates'] is not None)
        independent={q:8*len(encode(b,q))/(b.width*b.height) for q in range(1,101)}
        assert all(independent[q]==old[str(q)] for q in independent)
        save_json(sanity,dict(time=now(),dct_roundtrip=True,constant_nonmultiple_border_finite=True,constant_invalid_energy_flag=True,
                             independent_first_source_B_Q1to100_matches=True,feature_inputs='LR plus B-only rates and known budget; no HR/SR'))
    with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        for i,ident in enumerate(pool.map(prepare_one,manifest()),1):
            if i%50==0:print('QUANT_FEATURES',i,ident,flush=True)
    if not (OUT/'scaler.json').exists():
        mean=np.zeros(8,np.float64);second=np.zeros(8,np.float64);n=0
        for row in manifest():
            if row['split']!='train':continue
            with np.load(OUT/f"features/{row['id']}.npz") as z:feat=z['features'].astype(np.float64)
            with np.load(RUN/f"labels/{row['id']}.npz") as z:area=z['areas'].astype(np.float64)
            area/=area.sum()
            mean+=(feat*area[None,None]).sum((2,3)).mean(0)
            second+=(feat*feat*area[None,None]).sum((2,3)).mean(0);n+=1
        assert n==720
        mean/=n;second/=n;std=np.maximum(np.sqrt(np.maximum(second-mean**2,0)),.05)
        save_json(OUT/'scaler.json',dict(time=now(),channels=CHANNELS,mean=mean.tolist(),std=std.tolist(),training_sources=n,clip=[-5,5]))
    save_json(OUT/'preparation_complete.json',dict(time=now(),sources=800,features=8,train_scaler_only=True))
    print('QUANT_PREPARATION_COMPLETE',flush=True)


class QuantController(nn.Module):
    def __init__(self):
        super().__init__();self.base=Controller()
        self.base.encoder[0]=nn.Conv2d(12,24,3,stride=2,padding=1)

    def forward(self,lr,rate,features,use_quant):
        n,_,h,w=lr.shape
        budget=torch.as_tensor(rate,dtype=lr.dtype,device=lr.device).reshape(-1)
        if len(budget)==1:budget=budget.expand(n)
        budget=torch.log(budget/RATES[0])/math.log(RATES[1]/RATES[0])
        q=features if use_quant else torch.zeros_like(features)
        q=q.repeat_interleave(64,-2).repeat_interleave(64,-1)[...,:h,:w]
        x=torch.cat([lr*2-1,budget[:,None,None,None].expand(n,1,h,w),q],1)
        x=F.pad(x,(0,(-w)%64,0,(-h)%64),mode='replicate')
        logits=self.base.head(self.base.encoder(x));alpha=(logits.softmax(1)*self.base.levels).sum(1)
        return logits,alpha


def load_scaler():
    s=json.loads((OUT/'scaler.json').read_text())
    return np.array(s['mean'],np.float32)[None,:,None,None],np.array(s['std'],np.float32)[None,:,None,None]


def standardized(row,scaler):
    with np.load(OUT/f"features/{row['id']}.npz") as z:raw=z['features']
    return torch.from_numpy(np.clip((raw-scaler[0])/scaler[1],-5,5))


def weights_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def val_init(snapshot,arm):
    global VAL_MODEL,SCALER,VAL_ARM
    td.init_worker();torch.set_num_threads(4)
    state=torch.load(snapshot,map_location='cpu',weights_only=False)
    VAL_MODEL=QuantController().eval();VAL_MODEL.load_state_dict(state['model']);VAL_MODEL.requires_grad_(False)
    SCALER=load_scaler();VAL_ARM=arm


@torch.inference_mode()
def val_source(row):
    lr,gt,b,s=assets(row);td.METRIC.set_gt(gt)
    features=standardized(row,SCALER);records=[]
    for ri,rate in enumerate(RATES):
        _,alpha=VAL_MODEL(tensor(lr)[None],rate,features[ri][None],VAL_ARM=='rgb_budget_quant')
        grid=alpha[0].numpy();amap=alpha_map(grid,gt.width,gt.height)
        for method,im in [('regional',blend(b,s,amap)),('predicted_uniform',blend(b,s,float(amap.mean())))]:
            enc=td.Encodes(im);result=enc.result(rate)
            if result is None:
                q=min(enc.rates,key=lambda q:(abs(enc.rates[q]-rate),q))
                result=dict(interp_lpips=None,lpips=enc.score(q),bpp=enc.rates[q],quality=q,relative_error=abs(enc.rates[q]-rate)/rate,bracket=None,exhaustive=True)
            records.append(dict(id=row['id'],target=rate,method=method,alpha_mean=float(amap.mean()),**result))
    return records


def validate(model,arm,epoch):
    folder=OUT/arm/f'dev/epoch_{epoch:03d}';folder.mkdir(parents=True,exist_ok=True)
    snapshot=folder/'snapshot.pt';torch.save(dict(model=model.state_dict(),epoch=epoch),snapshot)
    records=[]
    with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=val_init,initargs=(str(snapshot),arm)) as pool:
        for batch in pool.map(val_source,[r for r in manifest() if r['split']=='dev']):records.extend(batch)
    values=[r['interp_lpips'] if r['interp_lpips'] is not None else 1. for r in records if r['method']=='regional']
    assert len(values)==160
    summary=dict(time=now(),arm=arm,epoch=epoch,selection_score=float(np.mean(values)),missing_brackets=sum(r['interp_lpips'] is None for r in records),
                 by_rate={str(rate):float(np.mean([r['interp_lpips'] if r['interp_lpips'] is not None else 1. for r in records if r['target']==rate and r['method']=='regional'])) for rate in RATES})
    save_json(folder/'metrics.json',records);save_json(folder/'summary.json',summary)
    print('ABLATION_VALIDATION',json.dumps(summary),flush=True)
    return summary


def train(arm):
    p=freeze();assert (OUT/'preparation_complete.json').exists()
    if (OUT/arm/'complete.json').exists():return
    torch.set_num_threads(8);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    torch.set_float32_matmul_precision('highest')
    model=QuantController().float().train();initial=weights_digest(model)
    folder=OUT/arm;folder.mkdir(parents=True,exist_ok=True)
    if not (OUT/'initialization.json').exists():save_json(OUT/'initialization.json',dict(time=now(),initial_weights_sha256=initial,parameters=sum(x.numel() for x in model.parameters())))
    assert initial==json.loads((OUT/'initialization.json').read_text())['initial_weights_sha256']
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=30)
    scaler=load_scaler();cache={};samples=[]
    for row in manifest():
        if row['split']!='train':continue
        with np.load(RUN/f"labels/{row['id']}.npz") as z:
            cache[row['id']]=dict(lr=tensor(rgb(ROOT/row['lr']))[None],features=standardized(row,scaler),
                                  cost=torch.from_numpy(z['costs']),areas=torch.from_numpy(z['areas'])[None])
            assert z['valid'].all()
        samples += [(row['id'],ri) for ri in range(2)]
    best=float('inf');best_epoch=None;bad_checks=0;start=0
    if (folder/'latest.pt').exists():
        old=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        assert old['protocol_sha256']==sha(PROTOCOL)
        model.load_state_dict(old['model']);optimizer.load_state_dict(old['optimizer']);scheduler.load_state_dict(old['scheduler'])
        best=old['best_score'];best_epoch=old['best_epoch'];bad_checks=old['bad_checks'];start=old['epoch']
    for epoch in range(start+1,31):
        model.train();order=samples.copy();random.Random(SEED+epoch).shuffle(order);loss_sum=0.;begin=time.time()
        for base in range(0,len(order),8):
            optimizer.zero_grad(set_to_none=True);group=order[base:base+8]
            for ident,ri in group:
                d=cache[ident];logits,alpha=model(d['lr'],RATES[ri],d['features'][ri][None],arm=='rgb_budget_quant')
                loss=objective(logits,alpha,d['cost'][ri][None],d['areas']);assert torch.isfinite(loss)
                (loss/len(group)).backward();loss_sum+=float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            if base%320==0:
                save_json(OUT/'status.json',dict(time=now(),stage='training',arm=arm,epoch=epoch,samples=base+len(group),total_samples=1440,loss=loss_sum/(base+len(group))))
        scheduler.step();val=None
        if epoch%2==0:
            save_json(OUT/'status.json',dict(time=now(),stage='validation',arm=arm,epoch=epoch))
            val=validate(model,arm,epoch)
            if val['selection_score']<best-1e-4:
                best=val['selection_score'];best_epoch=epoch;bad_checks=0
                torch.save(dict(model=model.state_dict(),epoch=epoch,arm=arm,protocol_sha256=sha(PROTOCOL),scaler_sha256=sha(OUT/'scaler.json')),folder/'best.pt')
            else:bad_checks+=1
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,
                   best_score=best,best_epoch=best_epoch,bad_checks=bad_checks,arm=arm,protocol_sha256=sha(PROTOCOL))
        tmp=folder/'latest.tmp';torch.save(state,tmp);tmp.replace(folder/'latest.pt')
        with (folder/'history.jsonl').open('a') as f:f.write(json.dumps(dict(time=now(),epoch=epoch,loss=loss_sum/len(order),seconds=time.time()-begin,val=val,best_epoch=best_epoch,best_score=best if math.isfinite(best) else None,bad_checks=bad_checks))+'\n')
        print(f'ABLATION_EPOCH {arm} {epoch} loss={loss_sum/len(order):.6f} seconds={time.time()-begin:.1f}',flush=True)
        if val and bad_checks>=3:break
    save_json(folder/'complete.json',dict(time=now(),arm=arm,best_epoch=best_epoch,best_score=best,epochs_completed=epoch,early_stopped=bad_checks>=3))


def pipeline():
    p=freeze();prepare()
    for arm in p['arms']:train(arm)
    changed=[name for name,digest in p['protected_sha256'].items() if sha(ROOT/name)!=digest]
    assert not changed,changed
    save_json(OUT/'training_complete.json',dict(time=now(),arms=p['arms'],changed=changed,protected_files=len(p['protected_sha256'])))
    print('QUANT_ABLATION_TRAINING_COMPLETE',flush=True)


def smoke():
    torch.set_num_threads(4)
    row=manifest()[0];lr=rgb(ROOT/row['lr']);features=torch.from_numpy(quant_features(lr,[30,80]))
    raw=tensor(lr)[None]
    torch.manual_seed(SEED);a=QuantController()
    torch.manual_seed(SEED);b=QuantController()
    assert weights_digest(a)==weights_digest(b)
    logits0,alpha0=a(raw,RATES[0],features[0][None],False)
    logitsz,alphaz=a(raw,RATES[0],torch.zeros_like(features[0][None]),True)
    assert torch.equal(logits0,logitsz) and torch.equal(alpha0,alphaz)
    with np.load(RUN/f"labels/{row['id']}.npz") as z:cost=torch.from_numpy(z['costs'][0])[None];areas=torch.from_numpy(z['areas'])[None]
    optimizer=torch.optim.AdamW(a.parameters(),lr=2e-4)
    loss=objective(logits0,alpha0,cost,areas);loss.backward();optimizer.step();optimizer.zero_grad()
    q=features[0][None]/10
    logits1,alpha1=a(raw,RATES[0],q,True);loss1=objective(logits1,alpha1,cost,areas);loss1.backward()
    assert a.base.encoder[0].weight.grad[:,4:].abs().sum()>0
    assert alpha1.shape==cost.shape[:1]+cost.shape[2:] and torch.isfinite(loss1)
    save_json(OUT/'smoke.json',dict(time=now(),identical_initialization=True,zero_mask_exact_equivalence=True,gradient_reaches_quant_channels=True,
                                  original_labels_shape_matches=True,float32_only=all(v.dtype==torch.float32 for v in a.parameters()),
                                  parameters=sum(v.numel() for v in a.parameters())))
    print('QUANT_ABLATION_SMOKE_OK',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','smoke','prepare','train_rgb','train_quant','pipeline']);arg=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if arg.stage=='freeze':freeze()
    elif arg.stage=='smoke':smoke()
    elif arg.stage=='prepare':prepare()
    elif arg.stage=='train_rgb':train('rgb_budget')
    elif arg.stage=='train_quant':train('rgb_budget_quant')
    else:pipeline()
