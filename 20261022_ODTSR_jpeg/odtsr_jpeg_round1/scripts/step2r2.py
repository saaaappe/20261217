#!/usr/bin/env python3
"""Step2 round 2: frozen repair controls and same-learner guidance ablations.

All 40 existing images are development/diagnostic data after round 1.
No new independent-test claim is made by this program.
"""
import argparse
import json
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from step1_jpeg import ROOT, rows, bicubic
from step2_prepare import (OUT as OLD, SEED, AC, coeffs, grad, corr, grid,
                           structure, consistency, quant_cost, tables, read_frame, sha)
from step2_fit import design, weights, per_image, summarize

OUT=ROOT/'runs/step2_round2'
CONFIG=ROOT/'configs/step2_round2_protocol.json'
THRESHOLD_DN=.25


def patch_validity(ycc,lr_y):
    """Physical denominator tests in 8-bit DN, independent of all labels."""
    y=ycc[:,:,0].astype(float)
    gx,gy=grad(y);mag=np.hypot(gx,gy)
    c=coeffs(ycc)
    f={'v_s_grad':float(mag.mean()>THRESHOLD_DN),
       'v_s_dct':float(np.sqrt(np.mean(c[:,:,0,AC]**2))>THRESHOLD_DN)}
    for k,name in enumerate(('y','cb','cr')):
        f[f'v_q_{name}_ac']=float(np.sqrt(np.mean(c[:,:,k,AC]**2))>THRESHOLD_DN)
    lx,ly=grad(lr_y.astype(float))
    for axis in (0,1):
        valid=[]
        for lag in range(2,17):
            a=(slice(lag,None),slice(None)) if axis==0 else (slice(None),slice(lag,None))
            b=(slice(None,-lag),slice(None)) if axis==0 else (slice(None),slice(None,-lag))
            va=np.concatenate([lx[a].ravel(),ly[a].ravel()])
            vb=np.concatenate([lx[b].ravel(),ly[b].ravel()])
            if va.std()>THRESHOLD_DN and vb.std()>THRESHOLD_DN:
                # Match original normalization where the denominator is meaningful.
                valid.append(corr(va/255.,vb/255.))
        f[f'v_s_repeat_{axis}']=float(bool(valid))
        f[f'replace_s_repeat_max_{axis}']=max(valid) if valid else np.nan
        f[f'replace_s_repeat_mean_{axis}']=float(np.mean(valid)) if valid else np.nan
    im=Image.fromarray(y.astype(np.uint8))
    for factor in (2,4):
        low=im.resize((im.width//factor,im.height//factor),Image.Resampling.BICUBIC).resize(im.size,Image.Resampling.BICUBIC)
        ax,ay=grad(np.asarray(low,dtype=float));am=np.hypot(ax,ay)
        f[f'v_k_direction_{factor}']=float(mag.mean()>THRESHOLD_DN and am.mean()>THRESHOLD_DN)
        f[f'v_k_magnitude_ratio_{factor}']=float(mag.mean()>THRESHOLD_DN)
        f[f'v_k_magnitude_corr_{factor}']=float(mag.std()>THRESHOLD_DN and am.std()>THRESHOLD_DN)
    return f


def repair_frame(raw,valid):
    df=raw.merge(valid,on=['image_id','roi_id'],validate='many_to_one')
    masks={
        'v_s_grad':['s_coherence','s_orientation_entropy'],
        'v_s_dct':['s_dct_fraction_low','s_dct_fraction_mid','s_dct_fraction_high'],
    }
    for axis in (0,1):
        for stat in ('max','mean'):
            col=f's_repeat_{stat}_{axis}'
            df[col]=df.pop('replace_'+col)
    for ch in ('y','cb','cr'):
        masks[f'v_q_{ch}_ac']=[f'q_{ch}_zero_energy']
        df[f'v_c_{ch}_run']=(df[f'c_{ch}_nonzero_fraction']>0).astype(float)
        masks[f'v_c_{ch}_run']=[f'c_{ch}_zero_run_mean']
    for k in ('direction','magnitude_corr','magnitude_ratio'):
        for factor in (2,4):masks[f'v_k_{k}_{factor}']=[f'k_{k}_{factor}']
    for flag,columns in masks.items():df.loc[df[flag]==0,columns]=np.nan
    return df


def group_columns():
    original=json.loads((OLD/'feature_schema.json').read_text())
    flags={
        'structure':['v_s_grad','v_s_dct','v_s_repeat_0','v_s_repeat_1'],
        'quant':[f'v_q_{ch}_ac' for ch in ('y','cb','cr')],
        'cost':[f'v_c_{ch}_run' for ch in ('y','cb','cr')],
        'consistency':[f'v_k_{k}_{f}' for k in ('direction','magnitude_corr','magnitude_ratio') for f in (2,4)],
    }
    groups={g:original[g]+flags[g] for g in original}
    sets={
        'edge':['s_grad_mean','s_grad_p90'],
        'edge_valid':['s_grad_mean','s_grad_p90','s_contrast','v_s_grad'],
        'structure':groups['structure'], 'quant':groups['quant'],
        'structure_quant':groups['structure']+groups['quant'],
        'structure_quant_cost':groups['structure']+groups['quant']+groups['cost'],
        'full':sum(groups.values(),[]),
    }
    return original,groups,sets


def arms():
    original,groups,sets=group_columns()
    full=sum(original.values(),[])
    out={'budget':dict(columns=[],source='raw',learner='budget',clip=False)}
    for name,repair,clip in [('raw',False,False),('clip_only',False,True),
                             ('valid_only',True,False),('valid_clip',True,True)]:
        out['repair_'+name]=dict(columns=sets['full'] if repair else full,
                                 source='valid' if repair else 'raw',learner='ridge',clip=clip)
    for learner in ('ridge','tree'):
        for name,columns in sets.items():
            out[f'{learner}_{name}']=dict(columns=columns,source='valid',learner=learner,clip=learner=='ridge')
    return out


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if CONFIG.exists():
        check_frozen();print('Existing round-2 protocol verified',flush=True);return
    used={r['image_id'] for r in rows()}
    hr=ROOT/'data/DIV2K_valid_HR/DIV2K_valid_HR'
    lr=ROOT/'data/DIV2K_valid_LR_bicubic_X4/DIV2K_valid_LR_bicubic/X4'
    available={p.stem for p in hr.glob('*.png') if (lr/(p.stem+'x4.png')).is_file()}
    reserve=sorted(available-used);assert len(reserve)==60
    files=['scripts/step2r2.py','scripts/step2_prepare.py','scripts/step2_fit.py',
           'configs/manifest.csv','runs/step2/features.csv','runs/step2/labels.csv',
           'runs/step2/feature_schema.json','runs/step2/predictions.csv','runs/step2/evaluation.csv']
    protocol={
        'created_cst':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'scope':'repair and guidance diagnostics using existing 40 source images only',
        'inference_status':'all evaluations are exploratory after round-1 holdout inspection',
        'split':'original 25 explore for fit / original 15 reused_diagnostic; source-grouped five-fold OOF within the 25',
        'independent_images_reserved_not_used':reserve,
        'denominator_threshold_DN':THRESHOLD_DN,
        'repair':'undefined/weak denominator -> NaN + group-specific validity indicator; repeat statistics only use valid lags',
        'imputation':'each feature median from fitting fold only; all-missing training columns fallback to zero; no target-dependent values',
        'ridge':'fixed alpha=100; training-weighted StandardScaler; clip arms clamp transformed predictors to [-5,5] in training AND inference; predictions never clipped',
        'tree':'fixed ExtraTrees 160 trees, depth=8, min_samples_leaf=10, max_features=.8, random_state=20261026',
        'arms':arms(),'primary_arm':'tree_full',
        'primary_comparison':'tree_full versus tree_edge; compare to tree_structure for incremental compression signals',
        'repair_controls':'same alpha=100 Ridge, 2x2 validity handling / standardized predictor clipping',
        'model_selection':'none in this round; all arms fixed before new scores',
        'labels_and_rate_protocol':'identical to frozen round 1, target Q proxy B-only, fixed-Q unequal rates mechanism only',
        'primary_rate':.4541,'secondary_rates':[1.1334,2.3423],
        'statistics':'source-image equal-weight MAE, within-image Spearman and fractional-tie top25% lift; paired source bootstrap 2000 reps; exploratory intervals, no confirmatory significance claims',
        'visualization':'all 10 low-rate reused-diagnostic images, plus repaired 0843 fixed in advance',
        'hashes':{f:sha(ROOT/f) for f in files},
    }
    CONFIG.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n')
    print('Round-2 protocol frozen; 60 image IDs reserved',flush=True)


def check_frozen():
    protocol=json.loads(CONFIG.read_text())
    for file,digest in protocol['hashes'].items():assert sha(ROOT/file)==digest,file
    return protocol


def prepare():
    check_frozen();parts=OUT/'validity_parts';parts.mkdir(exist_ok=True)
    for n,source in enumerate(rows(),1):
        dest=parts/(source['image_id']+'.csv')
        if dest.exists():continue
        ycc=np.asarray(bicubic(source).convert('YCbCr'))
        with Image.open(ROOT/source['lr_path']) as im:lr=np.asarray(im.convert('YCbCr'))[:,:,0]
        results=[]
        for j,(x0,y0,x1,y1) in enumerate(grid(ycc.shape[1],ycc.shape[0])):
            results.append(dict(image_id=source['image_id'],roi_id=f'grid_{j:03d}',
                                **patch_validity(ycc[y0:y1,x0:x1],lr[y0//4:y1//4,x0//4:x1//4])))
        pd.DataFrame(results).to_csv(dest,index=False)
        print(f'Validity {n}/40 {source["image_id"]}',flush=True)
    valid=pd.concat([read_frame(parts/(r['image_id']+'.csv')) for r in rows()],ignore_index=True)
    valid.to_csv(OUT/'patch_validity.csv',index=False)
    raw=read_frame(OLD/'features.csv');df=repair_frame(raw,valid)
    assert len(df)==len(raw)
    original,groups,sets=group_columns()
    cols=sum(groups.values(),[])
    assert len(cols)==74 and not np.isinf(df[cols].to_numpy()).any()
    for c in sum(original.values(),[]):
        if c not in ['s_coherence','s_orientation_entropy'] and not ('fraction_' in c or 'repeat_' in c or c.startswith('k_') or c.endswith('_zero_energy') or c.endswith('_zero_run_mean')):
            assert np.allclose(df[c],raw[c]),c
    df.to_csv(OUT/'features_valid.csv',index=False)
    (OUT/'feature_schema.json').write_text(json.dumps(groups,indent=2)+'\n')
    missing=df.groupby(['regime','split'])[cols].agg(lambda s:int(s.isna().sum()))
    missing.to_csv(OUT/'missing_by_split.csv')
    print('FEATURES COMPLETE',df.shape,flush=True)


def preprocess_fit(x,w,clip):
    med=np.array([np.nanmedian(x[:,i]) if np.isfinite(x[:,i]).any() else 0. for i in range(x.shape[1])])
    filled=np.where(np.isfinite(x),x,med)
    scaler=StandardScaler().fit(filled,sample_weight=w)
    z=scaler.transform(filled)
    if clip:z=np.clip(z,-5,5)
    return z,dict(medians=med,scaler=scaler,clip=clip)


def preprocess_apply(x,state):
    z=state['scaler'].transform(np.where(np.isfinite(x),x,state['medians']))
    return np.clip(z,-5,5) if state['clip'] else z


def fit_model(train,test,arm,conditions):
    if arm['learner']=='budget':
        means=train.groupby(['condition','image_id']).u_post.mean().groupby('condition').mean()
        return test.condition.map(means).to_numpy(),{'means':means}
    x=design(train,arm['columns'],conditions);xx=design(test,arm['columns'],conditions)
    w=weights(train)
    x,prep=preprocess_fit(x,w,arm['clip']);xx=preprocess_apply(xx,prep)
    if arm['learner']=='ridge':model=Ridge(alpha=100.)
    else:model=ExtraTreesRegressor(n_estimators=160,max_depth=8,min_samples_leaf=10,
                                  max_features=.8,random_state=SEED,n_jobs=4)
    model.fit(x,train.u_post.to_numpy(),sample_weight=w)
    p=model.predict(xx)
    if arm['learner']=='tree':
        assert p.min()>=train.u_post.min()-1e-10 and p.max()<=train.u_post.max()+1e-10
    return p,dict(model=model,preprocess=prep,arm=arm,conditions=conditions)


def paired_metrics(im):
    keys=['regime','evaluation','image_id','condition']
    comparisons=[('repair_'+n,'repair_raw') for n in ('clip_only','valid_only','valid_clip')]
    for learner in ('ridge','tree'):
        for group in ('edge_valid','structure','quant','structure_quant','structure_quant_cost','full'):
            comparisons.append((learner+'_'+group,learner+'_edge'))
        for group in ('structure_quant','structure_quant_cost','full'):
            comparisons.append((learner+'_'+group,learner+'_structure'))
    results=[];rng=np.random.default_rng(SEED)
    for a,b in comparisons:
        paired=im[im.ablation==a].merge(im[im.ablation==b],on=keys,suffixes=('','_base'),validate='one_to_one')
        for key,g in paired.groupby(['regime','evaluation','condition']):
            r=dict(zip(['regime','evaluation','condition'],key),ablation=a,baseline=b,n_images=len(g))
            indices=rng.integers(0,len(g),(2000,len(g)))
            for metric in ('mae','spearman','top_u','top_lift'):
                v=(g[metric+'_base']-g[metric] if metric=='mae' else g[metric]-g[metric+'_base']).to_numpy()
                lo,hi=np.quantile(v[indices].mean(axis=1),[.025,.975])
                r[metric+'_improvement']=v.mean();r[metric+'_lo']=lo;r[metric+'_hi']=hi
            results.append(r)
    return pd.DataFrame(results)


def run():
    protocol=check_frozen()
    labels=read_frame(OLD/'labels.csv')
    data={name:read_frame(path).merge(labels,on=['image_id','roi_id','regime','condition'],validate='one_to_one')
          for name,path in [('raw',OLD/'features.csv'),('valid',OUT/'features_valid.csv')]}
    for df in data.values():assert len(df)==len(labels)
    predictions=[];models={};folds=[]
    for regime in ('target_bpp','fixed_q'):
        for arm_name,arm in protocol['arms'].items():
            frame=data[arm['source']];frame=frame[frame.regime==regime]
            train=frame[frame.split=='explore'].reset_index(drop=True)
            test=frame[frame.split=='holdout'].reset_index(drop=True)
            conditions=sorted(train.condition.unique().tolist())
            assert not set(train.image_id)&set(test.image_id)
            if arm_name=='budget':
                for fold,(tr,va) in enumerate(GroupKFold(5).split(train,groups=train.image_id)):
                    assert not set(train.iloc[tr].image_id)&set(train.iloc[va].image_id)
                    for i in train.iloc[va].image_id.unique():folds.append(dict(regime=regime,image_id=i,fold=fold))
            oof=np.full(len(train),np.nan)
            for tr,va in GroupKFold(5).split(train,groups=train.image_id):
                oof[va],_=fit_model(train.iloc[tr],train.iloc[va],arm,conditions)
            pred,model=fit_model(train,test,arm,conditions)
            models[(regime,arm_name)]=model
            for df,p,evaluation in [(train,oof,'explore_oof'),(test,pred,'reused_diagnostic')]:
                assert np.isfinite(p).all()
                out=df[['image_id','roi_id','condition','u_post']].copy()
                out['regime']=regime;out['ablation']=arm_name;out['evaluation']=evaluation;out['pred']=p
                predictions.append(out)
            print('FIT',regime,arm_name,flush=True)
    result=pd.concat(predictions,ignore_index=True);result.to_csv(OUT/'predictions.csv',index=False)
    with (OUT/'models.pkl').open('wb') as f:pickle.dump(models,f)
    pd.DataFrame(folds).to_csv(OUT/'cv_image_folds.csv',index=False)
    im=per_image(result);im.to_csv(OUT/'image_metrics.csv',index=False)
    summarize(im).to_csv(OUT/'evaluation.csv',index=False)
    paired_metrics(im).to_csv(OUT/'paired_bootstrap.csv',index=False)
    print('RUN COMPLETE',len(result),flush=True)


def tests():
    check_frozen()
    # Undefined ratios are missing, not a numerical zero that appears meaningful.
    synthetic=[];validity=[]
    cases={}
    for value in (0,16,128,255):cases['constant_'+str(value)]=np.full((256,256),value,dtype=np.uint8)
    y,x=np.mgrid[:256,:256]
    cases['ramp']=x.astype(np.uint8)
    cases['edge']=(x>=128).astype(np.uint8)*255
    cases['texture']=np.clip(128+50*np.sin(x/4)+30*np.cos(y/6),0,255).astype(np.uint8)
    for name,y in cases.items():
        im=Image.fromarray(y).convert('RGB');ycc=np.asarray(im.convert('YCbCr'))
        lr=np.asarray(Image.fromarray(y).resize((64,64),Image.Resampling.BICUBIC))
        c=coeffs(ycc)
        raw=dict(image_id=name,roi_id='grid_000',**structure(y,lr,c),**consistency(y),**quant_cost(c,tables(20)))
        v=dict(image_id=name,roi_id='grid_000',**patch_validity(ycc,lr))
        synthetic.append(raw);validity.append(v)
    repaired=repair_frame(pd.DataFrame(synthetic),pd.DataFrame(validity))
    const=repaired[repaired.image_id.str.startswith('constant')]
    assert (const.v_s_grad==0).all() and (const.v_s_dct==0).all()
    for col in ['s_coherence','s_dct_fraction_low','k_direction_2','k_magnitude_ratio_2','k_magnitude_corr_4','q_y_zero_energy','c_y_zero_run_mean']:
        assert const[col].isna().all(),col
    for col in ['s_grad_mean','s_grad_p90','s_contrast','s_dct_logenergy_ac']:
        assert np.allclose(const[col],0),col
    assert repaired[repaired.image_id=='texture'].v_s_grad.iloc[0]==1
    cols=group_columns()[2]['full']
    x=repaired[cols].to_numpy();z,state=preprocess_fit(x,np.ones(len(x)),True)
    assert np.isfinite(z).all() and np.abs(z).max()<=5
    extreme=np.ones((1,len(cols)))*1e20;extreme[0,0]=np.nan
    zz=preprocess_apply(extreme,state);assert np.isfinite(zz).all() and np.abs(zz).max()<=5
    # Imputation statistics are obtained only from fit inputs.
    tiny=np.array([[1.,np.nan],[3.,np.nan]])
    _,s=preprocess_fit(tiny,np.ones(2),False)
    assert np.array_equal(s['medians'],[2.,0.])
    assert np.isfinite(preprocess_apply(np.array([[np.nan,7.]]),s)).all()
    repaired.to_csv(OUT/'synthetic_feature_checks.csv',index=False)
    (OUT/'validation_initial.json').write_text(json.dumps({'synthetic_cases':list(cases),'constant_semantics':'passed',
        'train_only_imputation':'passed','finite_and_clipped_transforms':'passed','frozen_hashes':'passed'},indent=2)+'\n')
    print('SEMANTIC/IMPUTATION/BOUNDS TESTS PASSED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','prepare','run','tests'])
    args=parser.parse_args();{'freeze':freeze,'prepare':prepare,'run':run,'tests':tests}[args.stage]()
