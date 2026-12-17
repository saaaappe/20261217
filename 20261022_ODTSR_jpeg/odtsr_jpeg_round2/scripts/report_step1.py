"""CPU-only audit and descriptive analysis of the completed frozen Step1 run."""
import csv
import re
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import ImageDraw, ImageFont
from common import *

OUT=ROOT/'reports/step1_report_assets'
METHODS=['B','S','fixed','predicted_uniform','controller']
NAMES={'B':'Bicubic','S':'ODTSR','fixed':'Fixed alpha','predicted_uniform':'Predicted uniform','controller':'Regional controller'}


def csv_write(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True,parents=True)
    rows=manifest(); dev=[r for r in rows if r['split']=='dev']
    protocol=json.loads((ROOT/'configs/protocol.json').read_text())
    assert sha(ROOT/'configs/manifest.json')==protocol['manifest_sha256']
    for path,expected in json.loads((ROOT/'configs/code_sha256.json').read_text()).items():
        assert sha(ROOT/path)==expected,path
    assert len(rows)==800 and len(dev)==80 and len({r['id'] for r in rows})==800
    assert {r['id'] for r in rows}=={f'{i:04d}' for i in range(1,801)}
    valid=Counter(); grids=Counter()
    for row in rows:
        path=ROOT/row['sr']
        with Image.open(path) as im:
            assert im.mode=='RGB' and im.size==(row['width'],row['height'])
            im.verify()
        meta=json.loads((RUN/f"labels/{row['id']}.json").read_text())
        assert sha(path)==meta['sr_sha256']
        with np.load(RUN/f"labels/{row['id']}.npz") as z:
            assert z['costs'].shape==(2,5,math.ceil(row['height']/256),math.ceil(row['width']/256))
            assert np.isfinite(z['costs']).all() and z['areas'].sum()==row['width']*row['height']
            valid[row['split']]+=int(z['valid'].sum())
            grids[row['split']]+=z['areas'].size
    print('800 SR PNG integrity, teacher hashes and labels verified',flush=True)
    best=torch.load(RUN/'checkpoints/best.pt',map_location='cpu',weights_only=False)
    latest=torch.load(RUN/'checkpoints/latest.pt',map_location='cpu',weights_only=False)
    assert best['epoch']==10 and latest['epoch']==30
    for state in (best,latest):
        assert state['protocol_sha256']==sha(ROOT/'configs/protocol.json')
        assert all(torch.isfinite(v).all() for v in state['model'].values())
    optimizer_steps=sorted({int(x['step'].item()) for x in latest['optimizer']['state'].values()})
    assert optimizer_steps==[5400]
    model=Controller().eval();model.load_state_dict(best['model'])
    history=[json.loads(x) for x in (RUN/'history.jsonl').read_text().splitlines()]
    assert [x['epoch'] for x in history]==list(range(1,31))
    assert all(math.isfinite(x['loss']) for x in history)
    versions={}
    for name in ['epoch_010','epoch_020','epoch_030','best']:
        v=json.loads((RUN/f'dev/{name}/metrics.json').read_text())
        assert len(v)==800
        keys={(r['id'],r['target'],r['method']) for r in v}
        assert keys=={(r['id'],rate,m) for r in dev for rate in RATES for m in METHODS}
        assert all(math.isfinite(r['lpips']) and r['interp_lpips'] is not None and math.isfinite(r['interp_lpips']) for r in v)
        score=np.mean([r['interp_lpips'] for r in v if r['method']=='controller'])
        assert abs(score-json.loads((RUN/f'dev/{name}/summary.json').read_text())['selection_score'])<1e-12
        versions[name]=v
    assert versions['best']==versions['epoch_010']
    metrics=versions['best'];index={(r['id'],r['target'],r['method']):r for r in metrics}
    alpha_rows=[];cpu_replay=[]
    for row in dev:
        for rate in RATES:
            folder=RUN/f"dev/best/images/{row['id']}/{rate}"
            grid=np.load(folder/'alpha_grid.npy')
            assert np.isfinite(grid).all() and grid.min()>=0 and grid.max()<=1
            with np.load(RUN/f"labels/{row['id']}.npz") as z:
                area=z['areas']
            mean=float((grid*area).sum()/area.sum())
            sd=float(np.sqrt(((grid-mean)**2*area).sum()/area.sum()))
            alpha_rows.append(dict(id=row['id'],target=rate,mean=mean,spatial_std=sd,min=float(grid.min()),max=float(grid.max())))
            im=rgb(folder/'blend.png');record=index[row['id'],rate,'controller']
            payload=(folder/'controller.jpg').read_bytes()
            assert abs(8*len(payload)/(row['width']*row['height'])-record['bpp'])<1e-12
            assert encode(im,record['quality'])==payload
            with Image.open(folder/'alpha.png') as amap:
                assert amap.size==im.size==(row['width'],row['height'])
                amap.verify()
            if row in dev[:3]:
                with torch.inference_mode():
                    actual=model(tensor(rgb(ROOT/row['lr']))[None],rate)[1][0].numpy()
                assert np.isfinite(actual).all() and actual.min()>=0 and actual.max()<=1
                cpu_replay.append(dict(id=row['id'],target=rate,max_abs_alpha_diff=float(np.abs(actual-grid).max()),mean_abs_alpha_diff=float(np.abs(actual-grid).mean())))
    print('Checkpoints, 4 evaluations, 160 saved JPEG bytes and sampled CPU inference verified',flush=True)
    rng=np.random.default_rng(20261109)
    statistics=[];pairs=[];means=[]
    for rate in RATES:
        for method in METHODS:
            subset=[r for r in metrics if r['target']==rate and r['method']==method]
            means.append(dict(target=rate,method=method,n=len(subset),lpips=np.mean([r['interp_lpips'] for r in subset]),
                              mean_actual_bpp=np.mean([r['bpp'] for r in subset]),
                              target_match_n=sum(r['relative_error']<=.02 for r in subset)))
        for method in METHODS[:-1]:
            gains=[];strict=[]
            for row in dev:
                a=index[row['id'],rate,'controller'];b=index[row['id'],rate,method]
                gain=b['interp_lpips']-a['interp_lpips'];gains.append(gain)
                feasible=(a['relative_error']<=.02 and b['relative_error']<=.02 and abs(a['bpp']-b['bpp'])/rate<=.02)
                if feasible: strict.append(b['lpips']-a['lpips'])
                pairs.append(dict(id=row['id'],target=rate,baseline=method,gain=gain,
                                  strict=feasible,actual_gain=b['lpips']-a['lpips'],controller_bpp=a['bpp'],baseline_bpp=b['bpp']))
            gains=np.array(gains)
            ci=np.quantile(gains[rng.integers(0,len(gains),size=(5000,len(gains)))].mean(1),[.025,.975])
            statistics.append(dict(target=rate,baseline=method,n=len(gains),gain=float(gains.mean()),
                              ci_low=float(ci[0]),ci_high=float(ci[1]),median=float(np.median(gains)),
                              wins=int((gains>0).sum()),losses=int((gains<0).sum()),n_strict=len(strict),
                              strict_gain=float(np.mean(strict))))
    csv_write(OUT/'paired_comparisons.csv',statistics)
    csv_write(OUT/'per_source_gains.csv',pairs)
    csv_write(OUT/'method_means.csv',means)
    csv_write(OUT/'alpha_statistics.csv',alpha_rows)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    axes[0].plot([x['epoch'] for x in history],[x['loss'] for x in history],color='#2d6a8c')
    axes[0].set(xlabel='Epoch',ylabel='Training soft CE + TV',title='Training objective')
    axes[1].plot([10,20,30],[np.mean([r['interp_lpips'] for r in versions[f'epoch_{e:03d}'] if r['method']=='controller']) for e in [10,20,30]],'o-',color='#c44f38')
    axes[1].set(xlabel='Epoch',ylabel='Dev interpolated LPIPS (lower is better)',title='Whole-image validation')
    for ax in axes: ax.grid(alpha=.2)
    fig.savefig(OUT/'training_curves.png',dpi=180);fig.savefig(OUT/'training_curves.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,rate in zip(axes,RATES):
        stats=[s for s in statistics if s['target']==rate]
        vals=np.array([s['gain'] for s in stats]);lo=np.array([s['ci_low'] for s in stats]);hi=np.array([s['ci_high'] for s in stats])
        ax.errorbar(vals,np.arange(4),xerr=np.stack([vals-lo,hi-vals]),fmt='o',capsize=4,color='#2d6a8c')
        ax.set(yticks=np.arange(4),yticklabels=[NAMES[s['baseline']] for s in stats],title=f'{rate} bpp; dev N=80',xlabel='Baseline LPIPS - regional LPIPS (positive = gain)')
        ax.axvline(0,color='gray',lw=1);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.savefig(OUT/'paired_gains.png',dpi=180);fig.savefig(OUT/'paired_gains.pdf');plt.close(fig)
    worst=min((x for x in pairs if x['target']==RATES[0] and x['baseline']=='predicted_uniform'),key=lambda x:x['gain'])
    bestcase=max((x for x in pairs if x['target']==RATES[0] and x['baseline']=='predicted_uniform'),key=lambda x:x['gain'])
    cases=[(r,rate,'fixed_manifest_order') for r in dev[:3] for rate in RATES]
    for extra,kind in [(worst,'posthoc_worst'),(bestcase,'posthoc_best')]:
        cases.append((next(r for r in dev if r['id']==extra['id']),extra['target'],kind))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    visuals=[]
    for row,rate,kind in cases:
        lr,gt,b,s=assets(row);folder=RUN/f"dev/best/images/{row['id']}/{rate}"
        full=alpha_map(np.load(folder/'alpha_grid.npy'),gt.width,gt.height)
        images=[gt]
        for method,im in [('S',s),('fixed',blend(b,s,.5 if rate==RATES[0] else .75)),('predicted_uniform',blend(b,s,float(full.mean())))]:
            images.append(Image.open(io.BytesIO(encode(im,index[row['id'],rate,method]['quality']))).convert('RGB'))
        images += [rgb(folder/'controller.jpg'),rgb(folder/'alpha.png')]
        labels=['GT','JPEG ODTSR','JPEG fixed','JPEG predicted uniform','JPEG regional','Alpha (white=1)']
        size=384;canvas=Image.new('RGB',(size*6,2*size+76),'white');draw=ImageDraw.Draw(canvas)
        x0=(gt.width-size)//2;y0=(gt.height-size)//2;box=(x0,y0,x0+size,y0+size)
        for j,(im,label) in enumerate(zip(images,labels)):
            if 1<=j<=4:
                rec=index[row['id'],rate,['S','fixed','predicted_uniform','controller'][j-1]]
                short=['ODTSR','Fixed','Pred. uniform','Regional'][j-1]
                label=f"{short}: Q={rec['quality']}, bpp={rec['bpp']:.4f}"
            draw.text((j*size+8,6),label,fill='black',font=font)
            overview=im.copy();overview.thumbnail((size,size))
            canvas.paste(overview,(j*size+(size-overview.width)//2,30+(size-overview.height)//2))
            canvas.paste(im.crop(box),(j*size,size+54))
        draw.text((8,2*size+56),f"{row['id']} | target {rate} bpp | top: overview; bottom: native 384x384 center ROI {box} | {kind}",fill='black',font=font)
        filename=f"{row['id']}_{rate}_{kind}.png";canvas.save(OUT/filename)
        visuals.append(dict(id=row['id'],target=rate,selection=kind,path=filename,center_box=box))
    audit=dict(report_date='2026-11-09',completed=json.loads((RUN/'training_complete.json').read_text())['time'],
               sr_verified=800,label_sources=800,valid_source_rates=dict(valid),grid_regions=dict(grids),
               train_epochs=30,optimizer_steps=optimizer_steps[0],best_epoch=10,parameters=sum(p.numel() for p in model.parameters()),
               evaluation_records_per_version=800,final_jpegs_verified=160,best_replay_exact=True,
               manifest_and_frozen_code_hashes_match=True,
               checkpoint_sha256={n:sha(RUN/f'checkpoints/{n}.pt') for n in ['best','latest']},
               means=means,comparisons=statistics,visuals=visuals,worst_case=worst,best_case=bestcase,
               inference_cpu_samples=cpu_replay,bootstrap=dict(draws=5000,seed=20261109,unit='source image',scope='posthoc descriptive, selected dev checkpoint, no selection or multi-test adjustment'))
    save_json(OUT/'audit.json',audit)
    print(json.dumps(dict(comparisons=statistics,means=means,worst=worst,best=bestcase),indent=2),flush=True)


if __name__=='__main__':
    main()
