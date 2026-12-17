"""Regional CNN/Transformer comparison using frozen ODTSR outputs and teachers."""
import argparse
import concurrent.futures as cf
import csv
import io
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from common import (ROOT, RUN, RATES, ALPHAS, manifest, now, save_json, sha,
                    rgb, tensor, assets, alpha_map, blend, objective)
import quant_input_ablation as qa
import diagnose_teacher as td

OUT = ROOT/'runs/cnn_transformer_v1'
PROTOCOL = ROOT/'configs/cnn_transformer_v1.json'
REPORT = ROOT/'reports/Step1_CNN_Transformer对比实验报告.md'
ARMS = ['cnn_quant', 'cnn_transformer_quant']
SEED = 20261106
VAL_MODEL = None
SCALER = None
EXTRA = None


def dists_model():
    sys.path.insert(0,str(OUT/'vendor'))
    import DISTS_pytorch
    from pathlib import Path
    model=DISTS_pytorch.DISTS(load_weights=False).eval()
    # PyPI 0.1 resolves weights against sys.prefix; load its bundled weights explicitly.
    weights=torch.load(Path(DISTS_pytorch.__file__).parent/'weights.pt',map_location='cpu',weights_only=True)
    model.alpha.data.copy_(weights['alpha']);model.beta.data.copy_(weights['beta'])
    model.requires_grad_(False)
    return model


class RegionalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        # Initialize the entire original CNN first so both encoders start equal.
        self.base = qa.QuantController().base
        self.budget = nn.Sequential(nn.Linear(1,64), nn.SiLU(), nn.Linear(64,64))
        layer = nn.TransformerEncoderLayer(64,4,128,dropout=.1,activation='gelu',
                                            batch_first=True,norm_first=True)
        self.transformer = nn.TransformerEncoder(layer,2,norm=nn.LayerNorm(64),
                                                 enable_nested_tensor=False)
        # PyTorch clones layer initialization: independently initialize block 2.
        for name,p in self.transformer.layers[1].named_parameters():
            if p.ndim>1: nn.init.xavier_uniform_(p)
            elif name.endswith('bias'): nn.init.zeros_(p)
        self.classifier = nn.Linear(64,5)
        nn.init.zeros_(self.classifier.weight); nn.init.zeros_(self.classifier.bias)
        # The CNN's convolutional head is not part of the proposed token head.
        self.base.head = nn.Identity()

    @staticmethod
    def position(h,w,reference):
        y,x = torch.meshgrid(torch.arange(h,device=reference.device,dtype=reference.dtype),
                             torch.arange(w,device=reference.device,dtype=reference.dtype),indexing='ij')
        freq = torch.exp(-math.log(10000)*torch.arange(16,device=reference.device,dtype=reference.dtype)/16)
        return torch.cat([(x.reshape(-1,1)*freq).sin(),(x.reshape(-1,1)*freq).cos(),
                          (y.reshape(-1,1)*freq).sin(),(y.reshape(-1,1)*freq).cos()],1)[None]

    def forward(self,lr,rate,features,use_quant=True):
        n,_,h,w = lr.shape
        cond = torch.as_tensor(rate,device=lr.device,dtype=lr.dtype).reshape(-1)
        if len(cond)==1: cond=cond.expand(n)
        cond = torch.log(cond/RATES[0])/math.log(RATES[1]/RATES[0])
        q = features if use_quant else torch.zeros_like(features)
        q = q.repeat_interleave(64,-2).repeat_interleave(64,-1)[...,:h,:w]
        x = torch.cat([lr*2-1,cond[:,None,None,None].expand(n,1,h,w),q],1)
        x = F.pad(x,(0,(-w)%64,0,(-h)%64),mode='replicate')
        enc = self.base.encoder(x); gh,gw = enc.shape[-2:]
        tokens = enc.flatten(2).transpose(1,2)
        tokens = tokens+self.position(gh,gw,tokens)+self.budget(cond[:,None])[:,None]
        tokens = self.transformer(tokens)
        logits = self.classifier(tokens).transpose(1,2).reshape(n,5,gh,gw)
        return logits,(logits.softmax(1)*self.base.levels).sum(1)


def make_model(arm):
    return qa.QuantController() if arm=='cnn_quant' else RegionalTransformer()


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    # Training needs only a small fraction of the shared 24GB device.
    if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(.15)


def freeze():
    if PROTOCOL.exists(): return json.loads(PROTOCOL.read_text())
    assert (qa.OUT/'preparation_complete.json').exists()
    protected=[ROOT/'configs/manifest.json',ROOT/'configs/protocol.json',qa.PROTOCOL,
               qa.OUT/'scaler.json',RUN/'checkpoints/best.pt',qa.OUT/'rgb_budget_quant/best.pt',
               ROOT/'scripts/common.py',ROOT/'scripts/quant_input_ablation.py',
               ROOT/'scripts/diagnose_teacher.py',__file__]
    for r in manifest():
        protected += [ROOT/r['lr'],RUN/f"labels/{r['id']}.npz",qa.OUT/f"features/{r['id']}.npz"]
        if r['split']=='dev': protected += [ROOT/r['hr'],ROOT/r['sr']]
    protected=[__import__('pathlib').Path(p) for p in protected]
    p=dict(created=now(),seed=SEED,arms=ARMS,split='Frozen 720 train / 80 dev; no reserved test access',
           targets_bpp=RATES,alphas=ALPHAS,teacher='Original offline LPIPS costs; softmax(-cost/.02)',
           loss='Area-weighted soft CE + .01 TV, frozen ODTSR',
           inputs='LR RGB + budget + same eight train-standardized LR-only quant-response channels in both arms',
           cnn='Original quant-input CNN: six stride2 Conv/GN/SiLU stages, original convolutional head',
           transformer='Same CNN encoder -> one token per 64LR/256HR cell -> fixed 2D sinusoidal position + learned budget embedding -> 2 pre-norm blocks, d64, 4 heads, FFN128, dropout.1 -> LayerNorm -> Linear5 -> softmax expectation',
           initialization='Fresh seed20261106 in each arm; shared CNN encoder exactly identical; heads start uniform',
           optimizer='AdamW lr2e-4 weight_decay1e-4, accumulation8, clip1, cosine Tmax30',
           max_epochs=30,validate_every=2,early_stop_patience_checks=3,min_delta=.0001,
           selection='Full80 dev actual-JPEG interpolated LPIPS at both rates; missing bracket penalty1',
           device='Shared GPU, FP32, TF32 disabled, per-process allocator cap15%; CPU validation four workers',
           final_metrics=['LPIPS','DISTS','RGB PSNR','RGB SSIM','actual JPEG bpp','controller latency','controller peak GPU allocation','parameters'],
           metric_details='LPIPS Alex v0.1 full RGB image; DISTS-pytorch0.1 official prepare_image resize=True (short side256 if larger); PSNR/SSIM full RGB no crop, skimage default SSIM',
           rate_protocol='Exhaustive integer Q1..100; closest byte bpp; interpolate actual brackets; separately report strict target errors<=2% and pair gap<=2%',
           interpretation='Single seed, development-selected result; complete ODTSR generation then output blending, no SR compute saving claim',
           protected_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(protected)})
    save_json(PROTOCOL,p); return p


def state_save(path,model,**kwargs):
    state=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
               protocol_sha256=sha(PROTOCOL),scaler_sha256=sha(qa.OUT/'scaler.json'),**kwargs)
    tmp=path.with_suffix('.tmp'); torch.save(state,tmp); tmp.replace(path)


def val_init(snapshot,arm,extra):
    global VAL_MODEL,SCALER,EXTRA
    td.init_worker()
    state=torch.load(snapshot,map_location='cpu',weights_only=False)
    VAL_MODEL=make_model(arm).eval(); VAL_MODEL.load_state_dict(state['model'])
    VAL_MODEL.requires_grad_(False); SCALER=qa.load_scaler(); EXTRA=None
    if extra:
        EXTRA=dists_model()


@torch.inference_mode()
def val_source(row):
    lr,gt,b,s=assets(row); td.METRIC.set_gt(gt)
    features=qa.standardized(row,SCALER); records=[]
    if EXTRA is not None:
        from DISTS_pytorch.DISTS_pt import prepare_image
        dists_gt=prepare_image(gt,resize=True)
    for ri,rate in enumerate(RATES):
        _,alpha=VAL_MODEL(tensor(lr)[None],rate,features[ri][None],True)
        grid=alpha[0].numpy(); amap=alpha_map(grid,gt.width,gt.height)
        for method,im in [('regional',blend(b,s,amap)),('predicted_uniform',blend(b,s,float(amap.mean())))]:
            enc=td.Encodes(im); result=enc.result(rate)
            if result is None:
                q=min(enc.rates,key=lambda q:(abs(enc.rates[q]-rate),q))
                result=dict(interp_lpips=None,lpips=enc.score(q),bpp=enc.rates[q],quality=q,
                            relative_error=abs(enc.rates[q]-rate)/rate,bracket=None)
            if EXTRA is not None:
                from skimage.metrics import structural_similarity
                def extra_score(q):
                    with Image.open(io.BytesIO(enc.payload(q))) as dec: decoded=dec.convert('RGB')
                    a=np.asarray(decoded,np.float64); g=np.asarray(gt,np.float64)
                    mse=float(np.mean((a-g)**2))
                    return dict(dists=float(EXTRA(prepare_image(decoded,resize=True),dists_gt).item()),
                                psnr=10*math.log10(255**2/max(mse,1e-12)),
                                ssim=float(structural_similarity(a,g,data_range=255,channel_axis=2)))
                qs={int(result['quality'])}
                if result['bracket']: qs.update(int(q) for q in result['bracket'][:2])
                vals={q:extra_score(q) for q in qs}
                result.update(vals[result['quality']])
                for metric in ['dists','psnr','ssim']:
                    result['interp_'+metric]=None
                    if result['bracket']:
                        lo,hi,w=result['bracket']; result['interp_'+metric]=(1-w)*vals[lo][metric]+w*vals[hi][metric]
                folder=OUT/'final'/VAL_MODEL._arm/'images'/row['id']/str(rate)
                folder.mkdir(parents=True,exist_ok=True)
                (folder/f'{method}.jpg').write_bytes(enc.payload(result['quality']))
                if method=='regional':
                    np.save(folder/'alpha_grid.npy',grid)
                    Image.fromarray(np.rint(amap*255).astype('uint8')).save(folder/'alpha.png')
            records.append(dict(id=row['id'],target=rate,method=method,alpha_mean=float(amap.mean()),**result))
    return records


def final_val_init(snapshot,arm,extra):
    val_init(snapshot,arm,extra); VAL_MODEL._arm=arm


def validate(model,arm,epoch,extra=False):
    folder=OUT/'final'/arm if extra else OUT/arm/f'dev/epoch_{epoch:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    snapshot=folder/'snapshot.pt'; state_save(snapshot,model,epoch=epoch,arm=arm)
    records=[]; begin=time.time()
    with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),
                               initializer=final_val_init,initargs=(str(snapshot),arm,extra)) as pool:
        for i,batch in enumerate(pool.map(val_source,[r for r in manifest() if r['split']=='dev']),1):
            records.extend(batch)
            if i%8==0:
                print('VALIDATION_PROGRESS',arm,epoch,i,80,flush=True)
                save_json(OUT/'status.json',dict(time=now(),stage='final_metrics' if extra else 'validation',arm=arm,epoch=epoch,sources=i,total=80))
    regional=[r for r in records if r['method']=='regional']; assert len(regional)==160
    summary=dict(time=now(),arm=arm,epoch=epoch,seconds=time.time()-begin,
                 selection_score=float(np.mean([r['interp_lpips'] if r['interp_lpips'] is not None else 1. for r in regional])),
                 missing_brackets=sum(r['interp_lpips'] is None for r in regional),
                 by_rate={str(rate):float(np.mean([r['interp_lpips'] if r['interp_lpips'] is not None else 1. for r in regional if r['target']==rate])) for rate in RATES})
    save_json(folder/'metrics.json',records); save_json(folder/'summary.json',summary)
    print('VALIDATION',json.dumps(summary),flush=True); return summary


def train(arm,cache,samples):
    folder=OUT/arm; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists(): return
    setup(); model=make_model(arm).cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30)
    best=float('inf'); best_epoch=None; bad=0; start=0
    if (folder/'latest.pt').exists():
        old=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        assert old['protocol_sha256']==sha(PROTOCOL)
        model.load_state_dict(old['model']); opt.load_state_dict(old['optimizer']); sched.load_state_dict(old['scheduler'])
        best=old['best_score'];best_epoch=old['best_epoch'];bad=old['bad_checks'];start=old['epoch']
        torch.set_rng_state(old['rng_cpu']); torch.cuda.set_rng_state(old['rng_cuda'])
    for epoch in range(start+1,31):
        model.train(); order=samples.copy();random.Random(SEED+epoch).shuffle(order)
        total=0.;begin=time.time()
        for base in range(0,len(order),8):
            opt.zero_grad(set_to_none=True);group=order[base:base+8]
            for ident,ri in group:
                d=cache[ident]
                logits,alpha=model(d['lr'].cuda(),RATES[ri],d['features'][ri][None].cuda(),True)
                loss=objective(logits,alpha,d['cost'][ri][None].cuda(),d['areas'].cuda())
                assert torch.isfinite(loss);(loss/len(group)).backward();total+=float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if base%160==0:
                status=dict(time=now(),stage='training',arm=arm,epoch=epoch,samples=base+len(group),
                            total_samples=len(order),loss=total/(base+len(group)),gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)
                save_json(OUT/'status.json',status);print('TRAIN_UPDATE',json.dumps(status),flush=True)
        sched.step(); training_seconds=time.time()-begin;val=None
        if epoch%2==0:
            val=validate(model,arm,epoch)
            if val['selection_score']<best-1e-4:
                best=val['selection_score'];best_epoch=epoch;bad=0
                state_save(folder/'best.pt',model,epoch=epoch,arm=arm)
            else: bad+=1
        state_save(folder/'latest.pt',model,optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch,
                   arm=arm,best_score=best,best_epoch=best_epoch,bad_checks=bad,
                   rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state())
        record=dict(time=now(),epoch=epoch,loss=total/len(order),training_seconds=training_seconds,
                    seconds=time.time()-begin,val=val,best_epoch=best_epoch,best_score=best if math.isfinite(best) else None)
        with (folder/'history.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        print('EPOCH',arm,json.dumps(record),flush=True)
        if val and bad>=3: break
    save_json(folder/'complete.json',dict(time=now(),best_epoch=best_epoch,best_score=best,epochs_completed=epoch,early_stopped=bad>=3))
    del model,opt;torch.cuda.empty_cache()


def smoke():
    setup();scaler=qa.load_scaler(); row=manifest()[0]
    lr=tensor(rgb(ROOT/row['lr']))[None].cuda(); feat=qa.standardized(row,scaler)[0][None].cuda()
    torch.manual_seed(SEED); a=make_model(ARMS[0]).cuda()
    torch.manual_seed(SEED); b=make_model(ARMS[1]).cuda()
    assert qa.weights_digest(a.base.encoder)==qa.weights_digest(b.base.encoder)
    records=[]
    with np.load(RUN/f"labels/{row['id']}.npz") as z:
        cost=torch.from_numpy(z['costs'][0])[None].cuda();area=torch.from_numpy(z['areas'])[None].cuda()
    for arm,m in zip(ARMS,[a,b]):
        torch.cuda.reset_peak_memory_stats();begin=time.time()
        logits,alpha=m(lr,RATES[0],feat,True); assert alpha.shape==cost.shape[:1]+cost.shape[2:]
        assert torch.allclose(alpha,torch.full_like(alpha,.5))
        opt=torch.optim.AdamW(m.parameters(),lr=2e-4)
        loss=objective(logits,alpha,cost,area);loss.backward();opt.step();opt.zero_grad()
        logits,alpha=m(lr,RATES[1],feat,True);objective(logits,alpha,cost,area).backward()
        assert m.base.encoder[0].weight.grad[:,4:].abs().sum()>0
        if arm==ARMS[1]:
            assert m.transformer.layers[0].self_attn.in_proj_weight.grad.abs().sum()>0
            assert m.budget[0].weight.grad.abs().sum()>0
        m.eval()
        with torch.no_grad():
            x=m(lr,RATES[0],feat,True)[0]; y=m(lr,RATES[0],feat,True)[0]
            assert torch.equal(x,y)
            # Exercise a partial right/bottom cell independent of dataset geometry.
            edge=m(torch.rand(1,3,67,65,device='cuda'),RATES[0],torch.zeros(1,8,2,2,device='cuda'),True)[1]
            assert edge.shape==(1,2,2) and torch.isfinite(edge).all()
        records.append(dict(arm=arm,parameters=sum(p.numel() for p in m.parameters()),
                            peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.time()-begin))
    dm=dists_model()
    with torch.inference_mode():
        t=torch.rand(1,3,256,256); assert abs(dm(t,t).item())<1e-5
    save_json(OUT/'smoke.json',dict(time=now(),device=torch.cuda.get_device_name(),shared_encoder_equal=True,
              uniform_initial_head=True,quant_and_attention_and_budget_gradients=True,edge_shape=True,
              deterministic_eval=True,dists_identity=True,models=records))
    if (OUT/'failure.json').exists(): (OUT/'failure.json').rename(OUT/'smoke_attempt1_failure.json')
    print('CNN_TRANSFORMER_SMOKE_OK',records,flush=True)


@torch.inference_mode()
def benchmark(arm):
    setup();model=make_model(arm).cuda().eval()
    model.load_state_dict(torch.load(OUT/arm/'best.pt',map_location='cpu',weights_only=False)['model'])
    scaler=qa.load_scaler();records=[]
    for row in [r for r in manifest() if r['split']=='dev'][:8]:
        x=tensor(rgb(ROOT/row['lr']))[None].cuda();q=qa.standardized(row,scaler)[0][None].cuda()
        for _ in range(5): model(x,RATES[0],q,True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(); times=[]
        for _ in range(20):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record();model(x,RATES[0],q,True);b.record();b.synchronize();times.append(a.elapsed_time(b))
        records.append(dict(id=row['id'],controller_ms=float(np.median(times)),peak_mib=torch.cuda.max_memory_allocated()/2**20))
    result=dict(arm=arm,parameters=sum(p.numel() for p in model.parameters()),sources=records,
                median_ms=float(np.median([r['controller_ms'] for r in records])),
                peak_mib=max(r['peak_mib'] for r in records),scope='Controller only, shared busy GPU; excludes quant feature extraction, ODTSR, blending and JPEG')
    save_json(OUT/arm/'benchmark.json',result); del model;torch.cuda.empty_cache()


def report():
    records=[]
    for arm in ARMS:
        records += [dict(r,arm=arm) for r in json.loads((OUT/'final'/arm/'metrics.json').read_text())]
    def write_csv(path,data):
        keys=sorted({k for r in data for k in r})
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(data)
    write_csv(OUT/'quality_per_source.csv',records)
    means=[]; pairs=[]
    for rate in RATES:
        for arm in ARMS:
            group=[r for r in records if r['arm']==arm and r['target']==rate and r['method']=='regional']
            means.append(dict(arm=arm,target=rate,n=len(group),missing_brackets=sum(r['interp_lpips'] is None for r in group),**{
                k:float(np.mean([r[k] for r in group if r.get(k) is not None]))
                for k in ['interp_lpips','interp_dists','interp_psnr','interp_ssim','bpp','relative_error']}))
        a={r['id']:r for r in records if r['arm']==ARMS[0] and r['target']==rate and r['method']=='regional'}
        b={r['id']:r for r in records if r['arm']==ARMS[1] and r['target']==rate and r['method']=='regional'}
        for metric,sign in [('lpips',1),('dists',1),('psnr',-1),('ssim',-1)]:
            common=[i for i in a if a[i]['interp_'+metric] is not None and b[i]['interp_'+metric] is not None]
            gains=np.array([sign*(a[i]['interp_'+metric]-b[i]['interp_'+metric]) for i in common])
            strict=[i for i in common if a[i]['relative_error']<=.02 and b[i]['relative_error']<=.02 and abs(a[i]['bpp']-b[i]['bpp'])/rate<=.02]
            ci=np.quantile(gains[np.random.default_rng(SEED).integers(0,len(gains),(5000,len(gains)))].mean(1),[.025,.975]) if len(gains) else [None,None]
            pairs.append(dict(target=rate,metric=metric,n=len(common),mean_improvement=float(gains.mean()) if len(gains) else None,
                              ci95=list(ci),improved=int((gains>0).sum()),strict_n=len(strict),
                              strict_improvement=float(np.mean([sign*(a[i][metric]-b[i][metric]) for i in strict])) if strict else None))
    save_json(OUT/'summary.json',dict(time=now(),means=means,pairs=pairs));write_csv(OUT/'quality_summary.csv',means)
    table='| 模型 | 目标bpp | LPIPS↓ | DISTS↓ | PSNR↑ | SSIM↑ | 实际平均bpp |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in means:
        table+=f"| {r['arm']} | {r['target']} | {r['interp_lpips']:.6f} | {r['interp_dists']:.6f} | {r['interp_psnr']:.3f} | {r['interp_ssim']:.5f} | {r['bpp']:.5f} |\n"
    historical=json.loads((ROOT/'reports/quant_input_ablation_v1_assets/summary.json').read_text())['means']
    historical_table='| 历史CNN | 目标bpp | LPIPS↓ |\n|---|---:|---:|\n'
    for r in historical:
        if r['method'] in ['rgb_budget','rgb_budget_quant']:
            historical_table+=f"| {r['method']} (CPU历史训练) | {r['target']} | {r['mean_lpips']:.6f} |\n"
    original=json.loads((RUN/'dev/best/metrics.json').read_text())
    for rate in RATES:
        group=[r['interp_lpips'] for r in original if r['target']==rate and r['method']=='controller' and r['interp_lpips'] is not None]
        historical_table+=f"| 原始RGB+bpp CNN (step1) | {rate} | {np.mean(group):.6f} |\n"
    benches=[json.loads((OUT/arm/'benchmark.json').read_text()) for arm in ARMS]
    report_text='# CNN + Regional Transformer 与 CNN 对比\n\n'
    report_text+=f'完成时间：{now()}。冻结ODTSR、720/80源图划分和教师，训练两组新控制器；两组都使用量化响应。单种子、开发集选模结果。\n\n'+table
    report_text+='\n质量列使用真实JPEG码率两侧插值；实际bpp来自最近整数Q。严格实测配对结果及有效样本数见 summary.json，逐图指标见 quality_per_source.csv。\n\n'
    report_text+=historical_table+'\n历史CNN使用CPU训练，仅作已有结果参考；直接架构对照是本轮相同GPU、相同输入重新训练的两组。\n\n'
    for pair in pairs:
        report_text+=f"- {pair['target']} bpp {pair['metric']}：Transformer改善 {pair['mean_improvement']:+.6f}，{pair['improved']}/{pair['n']} 图改善；描述性95%区间 {pair['ci95']}。\n"
    report_text+='\n控制器开销（共享GPU，首8张开发图，5次预热/20次重复，不含特征提取、ODTSR、混合与JPEG）：\n\n'
    for b in benches:report_text+=f"- {b['arm']}：{b['parameters']:,} 参数，中位数 {b['median_ms']:.3f} ms，峰值已分配显存 {b['peak_mib']:.1f} MiB。\n"
    report_text+='\n完整ODTSR缓存后混合，不能据此声称节省SR计算。未使用保留测试集；开发集重复选模，bootstrap区间仅描述本组图像，不覆盖种子和选模不确定性。DISTS使用原包prepare_image(resize=True)，短边大于256时缩至256；PSNR/SSIM为RGB全图、不裁边。MUSIQ/MANIQA与真实ODTSR端到端计时未包含在本次评测。\n\n'
    report_text+='协议：`configs/cnn_transformer_v1.json`；日志、权重、指标和JPEG/α图：`runs/cnn_transformer_v1/`。\n'
    REPORT.write_text(report_text)


def pipeline():
    setup();assert (OUT/'smoke.json').exists() and (OUT/'eval_smoke.json').exists()
    save_json(OUT/'status.json',dict(time=now(),stage='preparing',pid=os.getpid()))
    p=freeze()
    cache={};samples=[];scaler=qa.load_scaler()
    for row in manifest():
        if row['split']!='train':continue
        with np.load(RUN/f"labels/{row['id']}.npz") as z:
            assert z['valid'].all()
            cache[row['id']]=dict(lr=tensor(rgb(ROOT/row['lr']))[None],features=qa.standardized(row,scaler),
                                  cost=torch.from_numpy(z['costs']),areas=torch.from_numpy(z['areas'])[None])
        samples += [(row['id'],ri) for ri in range(2)]
    assert len(cache)==720 and len(samples)==1440
    save_json(OUT/'training_data_audit.json',dict(time=now(),train_sources=720,dev_sources=80,samples=1440))
    # Train the requested proposed controller first, then the matched baseline.
    for arm in reversed(ARMS):train(arm,cache,samples)
    for arm in ARMS:
        if not (OUT/'final'/arm/'metrics.json').exists():
            model=make_model(arm);state=torch.load(OUT/arm/'best.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']);validate(model,arm,state['epoch'],extra=True)
        benchmark(arm)
    changed=[name for name,digest in p['protected_sha256'].items() if sha(ROOT/name)!=digest]
    assert not changed,changed
    report()
    save_json(OUT/'complete.json',dict(time=now(),report=str(REPORT.relative_to(ROOT)),protected_files=len(p['protected_sha256']),changed=changed))
    save_json(OUT/'status.json',dict(time=now(),stage='complete',report=str(REPORT)))
    print('CNN_TRANSFORMER_COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','smoke','pipeline','report']);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        if args.stage=='freeze':freeze()
        elif args.stage=='smoke':smoke()
        elif args.stage=='report':report()
        else:pipeline()
    except Exception:
        save_json(OUT/'failure.json',dict(time=now(),stage=args.stage,traceback=traceback.format_exc()))
        save_json(OUT/'status.json',dict(time=now(),stage='failed',failure=str(OUT/'failure.json')))
        raise
