#!/usr/bin/env python3
"""Freeze Step2 protocol; extract LR-only features; measure fixed-Q patch labels."""
import argparse
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter, sobel

from step1_jpeg import ROOT, OBS_Q, bicubic, jpeg_bytes, rows, sr

OUT = ROOT / 'runs/step2'
CONFIG = ROOT / 'configs/step2_protocol.json'
SEED = 20261026
EPS = 1e-10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    if CONFIG.exists():
        print('Protocol already frozen:', CONFIG, flush=True)
        return
    source_files = ['configs/manifest.csv', 'configs/jpeg_targets.json',
                    'runs/main/patch_metrics.csv', 'runs/main/jpeg_scan.csv',
                    'scripts/step2_prepare.py', 'scripts/step2_fit.py']
    protocol = {
        'created_cst': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'seed': SEED, 'stage': 'predictive feasibility, not diffusion retraining',
        'inputs': 'LR-derived bicubic and native LR; known fixed Q or target bpp only',
        'forbidden_predictors': ['GT', 'SR', 'q_s', 'bpp_s', 'category', 'image_id',
                                 'u_pre', 'd_comp', 'LPIPS'],
        'split': 'original 25 explore / 15 holdout; five GroupKFold folds by source image',
        'holdout_caveat': 'Step1 aggregate holdout results were already reported; this is an existing diagnostic holdout, not a new externally blind dataset.',
        'grid': '256x256 HR, stride 256, complete tiles only; origin matches JPEG 8x8 grid',
        'target_label': 'Step1 strict matched whole-image rate U_post, then crop; no patch bpp claim',
        'target_quantization_proxy': 'B-only Q=1..100 scan nearest target (tie lower Q). Never use S-derived Q as a feature.',
        'fixed_q': list(OBS_Q),
        'fixed_q_label': 'LPIPS(J_Q(B)_patch,GT_patch)-LPIPS(J_Q(S)_patch,GT_patch); unequal rates allowed, mechanism experiment only',
        'features': {
            'structure': 'gradient mean/p90, structure tensor coherence, orientation entropy, native-LR gradient autocorrelation lags 2..16, log DCT band energy and fractions',
            'quant': 'Y/Cb/Cr orthonormal float DCT of Pillow YCbCr B; actual Pillow luminance/chroma tables; normalized amplitude, zeroed AC energy, boundary distance, band quantization MSE',
            'cost': 'quantized AC nonzero fraction, mean amplitude category, symbol/run counts, trailing zero fraction; proxies, not measured bits',
            'consistency': 'gradient direction agreement and magnitude correlation between B and B resized down by 2 or 4 and back',
        },
        'ablations': ['budget', 'budget_edge', 'budget_structure', 'budget_quant',
                      'budget_structure_quant', 'budget_structure_quant_cost',
                      'budget_structure_quant_cost_consistency'],
        'models': {'ridge_alpha': [1., 10., 100.],
                   'extra_trees': {'n_estimators': 160, 'max_depth': 8,
                                   'min_samples_leaf': [10, 30], 'max_features': .8}},
        'budget_features': 'one-hot known condition; feature interactions with centered log budget',
        'weighting': 'equal source-image/condition weight in training and metrics',
        'selection': 'target: out-of-fold equal-image MAE at lowest bpp; fixed Q: equal-image-condition MAE across five Q; pick hyperparameters and primary ablation using exploration only',
        'evaluation': ['image-balanced MAE', 'within-image Spearman (constant prediction=0)',
                       'top 25% selected U_post and gain over image mean; fractional ties',
                       'top 25% positive fraction', 'paired image bootstrap CI versus budget and edge'],
        'bootstrap': {'unit': 'source image', 'replicates': 2000, 'seed': SEED},
        'visual_selection': 'all holdout low-rate images; plus five original pilot images, marked exploration; no outcome-based showcase choice',
        'code_validation': 'DCT roundtrip, JPEG qtable validity, constant patch finite features, B-only Q lookup versus independent scan, split disjointness and feature allowlists',
        'source_sha256': {f: sha(ROOT/f) for f in source_files},
    }
    CONFIG.write_text(json.dumps(protocol, indent=2, ensure_ascii=False)+'\n')
    print('Frozen protocol:', CONFIG, flush=True)


def grid(w, h):
    return [(x,y,x+256,y+256) for y in range(0,h-255,256) for x in range(0,w-255,256)]


def read_frame(path):
    return pd.read_csv(path, dtype={'image_id':str})


def tables(q):
    with Image.open(io.BytesIO(jpeg_bytes(Image.new('RGB',(8,8)),int(q)))) as im:
        return np.stack([np.array(im.quantization[k],dtype=np.float64).reshape(8,8)
                         for k in (0,1,1)])


def coeffs(ycc):
    h,w,_=ycc.shape
    blocks=(ycc.astype(np.float64)-128).reshape(h//8,8,w//8,8,3).transpose(0,2,4,1,3)
    return dctn(blocks, type=2, norm='ortho', axes=(-2,-1))


FREQ = np.add.outer(np.arange(8),np.arange(8))
AC = FREQ > 0
BANDS = {'low':(FREQ>0)&(FREQ<=3), 'mid':(FREQ>=4)&(FREQ<=7), 'high':FREQ>=8}
ZIG = sorted([(i,j) for i in range(8) for j in range(8)],
             key=lambda ij:(sum(ij), ij[0] if sum(ij)%2 else -ij[0]))[1:]


def grad(y):
    return sobel(y,axis=1,mode='reflect')/8, sobel(y,axis=0,mode='reflect')/8


def corr(a,b):
    a=a.ravel()-np.mean(a); b=b.ravel()-np.mean(b)
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+EPS))


def structure(y, lr_y, c):
    gx,gy=grad(y/255.)
    mag=np.hypot(gx,gy)
    xx=gaussian_filter(gx*gx,2); yy=gaussian_filter(gy*gy,2); xy=gaussian_filter(gx*gy,2)
    coherence=np.sqrt((xx-yy)**2+4*xy*xy)/(xx+yy+EPS)
    hist=np.histogram(np.mod(np.arctan2(gy,gx),np.pi),bins=12,range=(0,np.pi),weights=mag)[0]
    hist=hist/(hist.sum()+EPS)
    f={'s_grad_mean':float(mag.mean()),'s_grad_p90':float(np.quantile(mag,.9)),
       's_coherence':float(np.sum(coherence*mag)/(mag.sum()+EPS)),
       's_orientation_entropy':float(-np.sum(hist*np.log(hist+EPS))/np.log(12)),
       's_contrast':float(np.std(y)/255)}
    lgx,lgy=grad(lr_y/255.)
    # Gradient autocorrelation suppresses slow brightness trends. Offsets are LR pixels.
    for axis in (0,1):
        values=[]
        for lag in range(2,17):
            a=(slice(lag,None),slice(None)) if axis==0 else (slice(None),slice(lag,None))
            b=(slice(None,-lag),slice(None)) if axis==0 else (slice(None),slice(None,-lag))
            va=np.concatenate([lgx[a].ravel(),lgy[a].ravel()])
            vb=np.concatenate([lgx[b].ravel(),lgy[b].ravel()])
            values.append(corr(va,vb))
        f[f's_repeat_max_{axis}']=max(values)
        f[f's_repeat_mean_{axis}']=float(np.mean(values))
    energy=float(np.mean(c[:,:,0,AC]**2))
    for name,mask in BANDS.items():
        e=float(np.mean(c[:,:,0,mask]**2))
        f[f's_dct_logenergy_{name}']=float(np.log1p(e))
        f[f's_dct_fraction_{name}']=float(np.sum(c[:,:,0,mask]**2)/(np.sum(c[:,:,0,AC]**2)+EPS))
    f['s_dct_logenergy_ac']=float(np.log1p(energy))
    return f


def consistency(y):
    im=Image.fromarray(y.astype(np.uint8))
    gx,gy=grad(y/255.)
    mag=np.hypot(gx,gy)
    f={}
    for factor in (2,4):
        low=im.resize((im.width//factor,im.height//factor),Image.Resampling.BICUBIC).resize(im.size,Image.Resampling.BICUBIC)
        ax,ay=grad(np.asarray(low,dtype=np.float64)/255.)
        am=np.hypot(ax,ay)
        dot=(gx*ax+gy*ay)/(mag*am+EPS)
        f[f'k_direction_{factor}']=float(np.sum(dot*mag)/(mag.sum()+EPS))
        f[f'k_magnitude_corr_{factor}']=corr(mag,am)
        f[f'k_magnitude_ratio_{factor}']=float(am.mean()/(mag.mean()+EPS))
    return f


def quant_cost(c,t):
    norm=c/t
    # Symmetric nearest-integer approximation; exact libjpeg integer DCT can differ.
    quant=np.sign(norm)*np.floor(np.abs(norm)+.5)
    error=(c-quant*t)**2
    f={}
    for channel,name in enumerate(('y','cb','cr')):
        a=norm[:,:,channel,AC]; raw=c[:,:,channel,AC]; z=quant[:,:,channel,AC]
        dist=.5-np.abs(a-np.rint(a))
        f[f'q_{name}_log_amplitude']=float(np.mean(np.log1p(np.abs(a))))
        f[f'q_{name}_zero_energy']=float(np.sum(raw**2*(z==0))/(np.sum(raw**2)+EPS))
        f[f'q_{name}_boundary_mean']=float(np.mean(dist))
        f[f'q_{name}_boundary_near']=float(np.mean(dist<.1))
        for band,mask in BANDS.items():
            f[f'q_{name}_log_mse_{band}']=float(np.log1p(np.mean(error[:,:,channel,mask])))
        seq=np.stack([quant[:,:,channel,i,j] for i,j in ZIG],axis=-1).reshape(-1,63)
        nonzero=seq!=0
        category=np.where(nonzero,np.floor(np.log2(np.maximum(np.abs(seq),1)))+1,0)
        trailing=np.where(nonzero,np.arange(1,64),0).max(axis=1)
        # Run statistics, not JPEG byte counts (DC prediction/Huffman/header excluded).
        positions=np.arange(63)[None,:]
        previous=np.maximum.accumulate(np.where(nonzero,positions,-1),axis=1)
        previous=np.concatenate([np.full((len(seq),1),-1),previous[:,:-1]],axis=1)
        runs=(positions-previous-1)[nonzero]
        f[f'c_{name}_nonzero_fraction']=float(nonzero.mean())
        f[f'c_{name}_category_mean']=float(category.mean())
        f[f'c_{name}_zero_run_mean']=float(np.mean(runs)) if len(runs) else 0.
        f[f'c_{name}_zrl_per_block']=float(np.sum(runs//16)/len(seq))
        f[f'c_{name}_trailing_zero_fraction']=float(np.mean((63-trailing)/63))
    return f


def validate():
    from scipy.fft import idctn
    rng=np.random.default_rng(SEED)
    a=rng.normal(size=(2,3,3,8,8))
    assert np.max(np.abs(idctn(dctn(a,norm='ortho',axes=(-2,-1)),norm='ortho',axes=(-2,-1))-a))<1e-10
    assert len(set(ZIG))==63 and (0,0) not in ZIG
    for q in OBS_Q:
        t=tables(q);assert t.shape==(3,8,8) and np.min(t)>=1
    ycc=np.full((256,256,3),128,dtype=np.uint8);c=coeffs(ycc)
    f={**structure(ycc[:,:,0],np.full((64,64),128),c),**consistency(ycc[:,:,0]),**quant_cost(c,tables(10))}
    assert all(np.isfinite(v) for v in f.values())
    manifest=rows();assert len(manifest)==40
    ex={r['image_id'] for r in manifest if r['split']=='explore'}
    ho={r['image_id'] for r in manifest if r['split']=='holdout'}
    assert len(ex)==25 and len(ho)==15 and not ex&ho
    print('PASS DCT/quantization/constant-feature/split checks',flush=True)


def features():
    assert CONFIG.exists(), 'Freeze protocol first'
    scan=read_frame(ROOT/'runs/main/jpeg_scan.csv')
    # Deliberately discard all S rows before deriving any predictor.
    scan=scan[scan.method=='B'].copy()
    targets=json.loads((ROOT/'configs/jpeg_targets.json').read_text())['targets_bpp']
    tq={q:tables(q) for q in range(1,101)}
    parts=OUT/'feature_parts';parts.mkdir(exist_ok=True)
    for index,source in enumerate(rows(),1):
        dest=parts/f"{source['image_id']}.csv"
        if dest.exists():
            print('features cached',source['image_id'],flush=True);continue
        b=bicubic(source); ycc=np.asarray(b.convert('YCbCr'))
        with Image.open(ROOT/source['lr_path']) as im:
            lr=np.asarray(im.convert('YCbCr'))[:,:,0]
            assert b.size==(im.width*4,im.height*4)
        sub=scan[scan.image_id==source['image_id']]
        conds=[('fixed_q',float(q),q,float(sub[sub.quality==q].bpp.iloc[0])) for q in OBS_Q]
        for r in targets:
            ordered=sub.assign(distance=np.abs(sub.bpp-r)).sort_values(['distance','quality'])
            best=ordered.iloc[0]
            conds.append(('target_bpp',r,int(best.quality),float(best.bpp)))
        result=[]
        for j,(x0,y0,x1,y1) in enumerate(grid(b.width,b.height)):
            patch=ycc[y0:y1,x0:x1]; c=coeffs(patch)
            st=structure(patch[:,:,0],lr[y0//4:y1//4,x0//4:x1//4],c)
            ks=consistency(patch[:,:,0])
            meta=dict(image_id=source['image_id'],split=source['split'],category=source['category'],
                      roi_id=f'grid_{j:03d}',x0=x0,y0=y0,x1=x1,y1=y1)
            cache={q:quant_cost(c,tq[q]) for q in set(cc[2] for cc in conds)}
            for regime,condition,q,bpp in conds:
                result.append({**meta,'regime':regime,'condition':condition,
                               'proxy_q_b':q,'proxy_bpp_b':bpp,**st,**ks,**cache[q]})
        pd.DataFrame(result).to_csv(dest,index=False)
        print(f'features {index}/40 {source["image_id"]}: {len(result)} rows',flush=True)
    df=pd.concat([read_frame(parts/f"{r['image_id']}.csv") for r in rows()],ignore_index=True)
    assert not df.duplicated(['image_id','roi_id','regime','condition']).any()
    cols=[c for c in df if c.startswith(('s_','q_','c_','k_'))]
    assert np.isfinite(df[cols].to_numpy()).all()
    df.to_csv(OUT/'features.csv',index=False)
    (OUT/'feature_schema.json').write_text(json.dumps({g:[c for c in cols if c.startswith(p)] for g,p in [('structure','s_'),('quant','q_'),('cost','c_'),('consistency','k_')]},indent=2))
    print('FEATURES COMPLETE',df.shape,flush=True)


def labels():
    assert CONFIG.exists(), 'Freeze protocol first'
    from step1_metrics import patch_lpips, metric
    import torch
    metric()
    parts=OUT/'fixed_label_parts';parts.mkdir(exist_ok=True)
    for index,source in enumerate(rows(),1):
        dest=parts/f"{source['image_id']}.csv"
        if dest.exists():
            print('labels cached',source['image_id'],flush=True);continue
        with Image.open(ROOT/source['hr_path']) as im:gt=im.convert('RGB')
        boxes=grid(gt.width,gt.height)
        pb=patch_lpips(bicubic(source),gt,boxes)
        ps=patch_lpips(sr(source),gt,boxes)
        result=[]
        for q in OBS_Q:
            post={}
            rates={}
            for method in ('B','S'):
                path=ROOT/f"runs/main/jpeg/observation/{method}/{source['image_id']}_q{q}.jpg"
                with Image.open(path) as im:decoded=im.convert('RGB')
                post[method]=patch_lpips(decoded,gt,boxes)
                rates[method]=8*path.stat().st_size/(gt.width*gt.height)
            for j,box in enumerate(boxes):
                result.append(dict(image_id=source['image_id'],roi_id=f'grid_{j:03d}',
                                   regime='fixed_q',condition=float(q),u_post=post['B'][j]-post['S'][j],
                                   u_pre=pb[j]-ps[j],d_comp=post['S'][j]-ps[j],
                                   label_q_b=q,label_q_s=q,label_bpp_b=rates['B'],label_bpp_s=rates['S']))
        pd.DataFrame(result).to_csv(dest,index=False)
        print(f'labels {index}/40 {source["image_id"]}: {len(result)} rows; peak CUDA {torch.cuda.max_memory_allocated()/2**20:.1f} MiB',flush=True)
    fixed=pd.concat([read_frame(parts/f"{r['image_id']}.csv") for r in rows()],ignore_index=True)
    target=read_frame(ROOT/'runs/main/patch_metrics.csv')
    target=target.rename(columns={'target_bpp':'condition','q_b':'label_q_b','q_s':'label_q_s',
                                  'bpp_b':'label_bpp_b','bpp_s':'label_bpp_s'})
    target['regime']='target_bpp'
    target=target[list(fixed)]
    data=pd.concat([fixed,target],ignore_index=True)
    assert not data.duplicated(['image_id','roi_id','regime','condition']).any()
    data.to_csv(OUT/'labels.csv',index=False)
    print('LABELS COMPLETE',data.shape,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','validate','features','labels'])
    args=parser.parse_args()
    {'freeze':freeze,'validate':validate,'features':features,'labels':labels}[args.stage]()
