#!/usr/bin/env python3
"""Source-grouped exploration CV, freeze choices, then evaluate existing holdout."""
import json
import math
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from step2_prepare import ROOT, OUT, CONFIG, SEED, read_frame, sha

ABLATIONS={
 'budget':[],
 'budget_edge':['s_grad_mean','s_grad_p90'],
 'budget_structure':['structure'],
 'budget_quant':['quant'],
 'budget_structure_quant':['structure','quant'],
 'budget_structure_quant_cost':['structure','quant','cost'],
 'budget_structure_quant_cost_consistency':['structure','quant','cost','consistency'],
}


def weights(df):
    n=df.groupby(['image_id','condition']).u_post.transform('size').to_numpy()
    w=1./n
    return w/w.mean()


def design(df,columns,conditions):
    onehot=np.column_stack([(df.condition.to_numpy()==c).astype(float) for c in conditions])
    if not columns:return onehot
    x=df[columns].to_numpy(dtype=float)
    budget=(np.log(df.condition.to_numpy())-np.mean(np.log(conditions)))[:,None]
    return np.column_stack([onehot,x,x*budget])


def fit_predict(train,test,columns,conditions,param):
    x=design(train,columns,conditions);xx=design(test,columns,conditions)
    w=weights(train);y=train.u_post.to_numpy()
    scaler=None
    if param['model']=='budget_mean':
        means={}
        for c,g in train.groupby('condition'):
            means[float(c)]=float(g.groupby('image_id').u_post.mean().mean())
        return test.condition.map(means).to_numpy(),dict(means=means)
    if param['model']=='ridge':
        scaler=StandardScaler().fit(x,sample_weight=w)
        x=scaler.transform(x);xx=scaler.transform(xx)
        model=Ridge(alpha=param['alpha'])
    else:
        model=ExtraTreesRegressor(n_estimators=160,max_depth=8,
                                 min_samples_leaf=param['min_samples_leaf'],max_features=.8,
                                 random_state=SEED,n_jobs=4)
    model.fit(x,y,sample_weight=w)
    return model.predict(xx),dict(model=model,scaler=scaler)


def selection_mae(df,pred,regime):
    a=df[['image_id','condition']].copy();a['error']=np.abs(df.u_post.to_numpy()-pred)
    if regime=='target_bpp':a=a[a.condition==df.condition.min()]
    return float(a.groupby(['image_id','condition']).error.mean().mean())


def top_weights(pred,fraction=.25):
    # Fractional membership at cutoff prevents arbitrary ordering in tied baselines.
    target=len(pred)*fraction
    cutoff=np.sort(pred)[-int(math.ceil(target))]
    w=(pred>cutoff).astype(float)
    tied=pred==cutoff
    w[tied]=(target-w.sum())/tied.sum()
    return w/w.sum()


def per_image(df):
    result=[]
    for (regime,ablation,split,image_id,condition),g in df.groupby(
            ['regime','ablation','evaluation','image_id','condition'],sort=True):
        y=g.u_post.to_numpy();p=g.pred.to_numpy()
        sp=float(spearmanr(y,p).statistic) if np.ptp(y)>1e-12 and np.ptp(p)>1e-12 else 0.
        w=top_weights(p)
        result.append(dict(regime=regime,ablation=ablation,evaluation=split,image_id=image_id,
                           condition=condition,n_patches=len(g),mae=float(np.mean(np.abs(y-p))),
                           spearman=sp,top_u=float(w@y),mean_u=float(y.mean()),
                           top_lift=float(w@y-y.mean()),top_positive=float(w@(y>0)),
                           positive_fraction=float((y>0).mean()),
                           oracle_top_u=float(top_weights(y)@y)))
    return pd.DataFrame(result)


def summarize(image_metrics):
    out=[]
    rng=np.random.default_rng(SEED)
    metrics=['mae','spearman','top_u','top_lift','top_positive','positive_fraction','oracle_top_u']
    for key,g in image_metrics.groupby(['regime','ablation','evaluation','condition'],sort=True):
        row=dict(zip(['regime','ablation','evaluation','condition'],key))
        row.update(n_images=len(g),n_patches=int(g.n_patches.sum()))
        inds=rng.integers(0,len(g),(2000,len(g)))
        for m in metrics:
            v=g[m].to_numpy();ci=np.quantile(v[inds].mean(axis=1),[.025,.975])
            row[m]=float(v.mean());row[m+'_lo']=float(ci[0]);row[m+'_hi']=float(ci[1])
        out.append(row)
    return pd.DataFrame(out)


def paired(image_metrics):
    result=[]
    rng=np.random.default_rng(SEED)
    keys=['regime','evaluation','image_id','condition']
    for baseline in ['budget','budget_edge']:
        b=image_metrics[image_metrics.ablation==baseline]
        for a,g in image_metrics.groupby('ablation'):
            if a==baseline:continue
            joined=g.merge(b,on=keys,suffixes=('','_base'),validate='one_to_one')
            for key,h in joined.groupby(['regime','evaluation','condition'],sort=True):
                row=dict(zip(['regime','evaluation','condition'],key));row.update(ablation=a,baseline=baseline,n_images=len(h))
                ind=rng.integers(0,len(h),(2000,len(h)))
                for m in ['mae','spearman','top_u','top_lift']:
                    # Positive values always mean improvement.
                    delta=(h[m+'_base']-h[m] if m=='mae' else h[m]-h[m+'_base']).to_numpy()
                    ci=np.quantile(delta[ind].mean(axis=1),[.025,.975])
                    row[m+'_improvement']=float(delta.mean());row[m+'_lo']=float(ci[0]);row[m+'_hi']=float(ci[1])
                result.append(row)
    return pd.DataFrame(result)


def main():
    assert CONFIG.exists()
    protocol=json.loads(CONFIG.read_text())
    for file,expected in protocol['source_sha256'].items():
        assert sha(ROOT/file)==expected, f'Frozen source changed: {file}'
    features=read_frame(OUT/'features.csv');labels=read_frame(OUT/'labels.csv')
    schema=json.loads((OUT/'feature_schema.json').read_text())
    data=features.merge(labels,on=['image_id','roi_id','regime','condition'],validate='one_to_one')
    assert len(data)==len(labels)
    assert np.isfinite(data.u_post).all()
    cols_by_a={a:[c for token in tokens for c in (schema[token] if token in schema else [token])]
               for a,tokens in ABLATIONS.items()}
    allowed={c for values in schema.values() for c in values}
    assert all(set(cs)<=allowed for cs in cols_by_a.values())
    folds=[];scores=[];choices={};oof_results=[];models={}
    params=[dict(model='ridge',alpha=a) for a in [1.,10.,100.]]+[
        dict(model='extra_trees',min_samples_leaf=n) for n in [10,30]]
    for regime,all_regime in data.groupby('regime',sort=True):
        train=all_regime[all_regime.split=='explore'].reset_index(drop=True)
        conditions=sorted(all_regime.condition.unique().tolist())
        cv=list(GroupKFold(n_splits=5).split(train,groups=train.image_id))
        for f,(tr,va) in enumerate(cv):
            assert not set(train.iloc[tr].image_id)&set(train.iloc[va].image_id)
            for i in sorted(train.iloc[va].image_id.unique()):folds.append(dict(regime=regime,image_id=i,fold=f))
        choices[regime]={}
        for ablation,cols in cols_by_a.items():
            candidates=[dict(model='budget_mean')] if ablation=='budget' else params
            best=None
            for param in candidates:
                pred=np.full(len(train),np.nan)
                for tr,va in cv:
                    pred[va],_=fit_predict(train.iloc[tr],train.iloc[va],cols,conditions,param)
                assert np.isfinite(pred).all()
                score=selection_mae(train,pred,regime)
                scores.append(dict(regime=regime,ablation=ablation,param=json.dumps(param,sort_keys=True),cv_mae=score))
                if best is None or score<best[0]:best=(score,param,pred)
            score,param,pred=best
            choices[regime][ablation]=dict(param=param,cv_mae=score,columns=cols,conditions=conditions)
            result=train[['image_id','roi_id','condition','u_post']].copy()
            result['regime']=regime;result['ablation']=ablation;result['pred']=pred;result['evaluation']='explore_oof'
            oof_results.append(result)
            print(f'CV {regime} {ablation}: MAE={score:.6f} {param}',flush=True)
        primary=min(choices[regime],key=lambda a:choices[regime][a]['cv_mae'])
        print('PRIMARY by exploration only',regime,primary,flush=True)
    # Persist every choice before producing any holdout scores.
    locked=dict(created_cst=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                protocol_sha256=sha(CONFIG),choices=choices,
                primary={r:min(d,key=lambda a:d[a]['cv_mae']) for r,d in choices.items()})
    lock_path=OUT/'model_selection_frozen.json'
    if lock_path.exists():
        old=json.loads(lock_path.read_text())
        assert old['choices']==locked['choices'], 'Selection changed after holdout evaluation'
    else:lock_path.write_text(json.dumps(locked,indent=2)+'\n')
    pd.DataFrame(scores).to_csv(OUT/'cv_candidates.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'cv_image_folds.csv',index=False)
    predictions=list(oof_results)
    for regime,all_regime in data.groupby('regime',sort=True):
        train=all_regime[all_regime.split=='explore'].reset_index(drop=True)
        test=all_regime[all_regime.split=='holdout'].reset_index(drop=True)
        assert not set(train.image_id)&set(test.image_id)
        for ablation,choice in choices[regime].items():
            pred,model=fit_predict(train,test,choice['columns'],choice['conditions'],choice['param'])
            models[(regime,ablation)]={**model,**choice}
            result=test[['image_id','roi_id','condition','u_post']].copy()
            result['regime']=regime;result['ablation']=ablation;result['pred']=pred;result['evaluation']='holdout'
            predictions.append(result)
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_csv(OUT/'predictions.csv',index=False)
    with (OUT/'models.pkl').open('wb') as f:pickle.dump(models,f)
    im=per_image(pred);im.to_csv(OUT/'image_metrics.csv',index=False)
    summary=summarize(im);summary.to_csv(OUT/'evaluation.csv',index=False)
    paired(im).to_csv(OUT/'paired_bootstrap.csv',index=False)
    # Quantization condition mismatch is diagnostic only, never used as an input.
    target=data[data.regime=='target_bpp'].drop_duplicates(['image_id','condition'])
    audit=target[['image_id','split','condition','proxy_q_b','proxy_bpp_b','label_q_s','label_bpp_s']].copy()
    audit['proxy_q_minus_s_q']=audit.proxy_q_b-audit.label_q_s
    audit['b_only_target_relative_error']=abs(audit.proxy_bpp_b-audit.condition)/audit.condition
    audit.to_csv(OUT/'target_proxy_audit.csv',index=False)
    print('FIT/EVALUATION COMPLETE',flush=True)
    print(summary[(summary.evaluation=='holdout')&(summary.regime=='target_bpp')&(summary.condition==summary[summary.regime=='target_bpp'].condition.min())][['ablation','n_images','mae','spearman','top_lift']].to_string(index=False),flush=True)


if __name__=='__main__':main()
