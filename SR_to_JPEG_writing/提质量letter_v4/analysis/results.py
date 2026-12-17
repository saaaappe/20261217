"""Rebuild Table I and check Fig. 4(b) with the included CSVs (Python 3.10+).
Pass odtsr_jpeg_round2 as an argument to refresh the per-image scores from disk.
"""
import csv, json, sys
from pathlib import Path
from random import Random
from statistics import fmean, mean, quantiles
from collections import defaultdict

here = Path(__file__).resolve().parent
models = [('odtsr','ODTSR','odtsr'),('tsd_sr','TSD-SR','tsdsr'),('codsr','CODSR','codsr'),
          ('pisa_sr','PiSA-SR','pisa'),('freqortho_sr','FreqOrtho-SR','freqortho'),
          ('fidesr','FiDeSR','fidesr')]
rates = [0.4541,0.55,0.65,0.75,0.85,0.95,1.05,1.1334]
common = [0.4541,0.65,1.1334]

def records(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))

def index(rows, key='target_bpp'):
    data = {(float(r[key]),r['source_id']):r for r in rows}
    assert len(data)==len(rows)
    return data

if len(sys.argv)>1:
    root = Path(sys.argv[1])
    dev = {r['id'] for r in json.loads((root/'configs/manifest.json').read_text()) if r['split']=='dev'}
    assert len(dev)==80
    runs = root/'runs'
    sp = runs/'区域控制器稳定性-第三步'
    transfer = runs/'backbone_quality'
    ref = index(records(sp/'per_source.csv'))
    diag = records(transfer/'transfer_diagnosis/per_source.csv')
    means = {(float(r['target_bpp']),r['source_id']):float(r['alpha_mean']) for r in
             records(runs/'区域控制器稳定性-第一步/per_source.csv') if float(r['lambda_value'])==0}
    samples=[]
    for model,name,cite in models:
        if model=='odtsr':
            data=index(records(sp/'bpp_curve/per_source.csv'))
            k1,k2='odtsr_jpeg_interp_lpips','interp_lpips'
            controls=ref
        else:
            data=index(records(transfer/model/'evaluation/per_source.csv'))
            k1,k2='lpips_jpeg_wo_cnn','lpips_jpeg_w_cnn'
            controls=index([r for r in diag if r['model']==model],'bpp')
        assert set(data)=={(r,i) for r in rates for i in dev}
        for r in rates:
            for i in sorted(dev):
                row=data[r,i]
                direct,regional,uniform=float(row[k1]),float(row[k2]),""
                if (r,i) in controls:
                    cmp=controls[r,i]
                    uniform=float(cmp['uniform_lpips'])
                    assert abs(regional-float(cmp.get('regional_lpips',cmp.get('interp_lpips'))))<2e-7
                    if model!='odtsr':
                        assert abs(float(cmp['alpha_mean'])-means[r,i])<2e-7
                        assert abs(direct-float(cmp['direct_lpips']))<2e-7
                samples.append((model,r,i,direct,regional,uniform))
    for row in records(here/'ac_cells.csv'):
        assert abs(float(row['mu'])-means[float(row['bpp']),row['id']])<1e-10
    with (here/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','target_bpp','source_id','direct','regional','uniform'])
        w.writerows(samples)

samples=records(here/'scores.csv')
dev={row['source_id'] for row in samples}
assert len(dev)==80 and len(samples)==len(models)*len(rates)*len(dev)
rows,tex=[],[]
paired=defaultdict(list)
for model,name,cite in models:
    data=index([row for row in samples if row['model']==model])
    assert set(data)=={(r,i) for r in rates for i in dev}
    gaps=[]
    for r in rates:
        direct,regional,uniform=[],[],[]
        for i in sorted(dev):
            row=data[r,i]
            direct.append(float(row['direct']))
            regional.append(float(row['regional']))
            if row['uniform']:
                uniform.append(float(row['uniform']))
                if r in common:
                    paired[i].append(uniform[-1]-regional[-1])
        assert len(uniform) in (0,80)
        gain=mean(direct)-mean(regional)
        extra=mean(uniform)-mean(regional) if uniform else None
        wins=lambda scores:sum(a>b for a,b in zip(scores,regional))
        gaps.append(gain)
        rows.append([model,r,mean(direct),mean(regional),gain,wins(direct),
                     mean(uniform) if uniform else '',extra if uniform else '',wins(uniform) if uniform else ''])
    print(name,'mean gain over direct JPEG',round(mean(gaps),7))
    assert min(gaps)>0
    cells=[name+r'~\cite{'+cite+'}']+[f'{v*1000:.2f}' for v in gaps]
    tex.append(' & '.join(cells)+r' \\')
with (here/'gains.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','target_bpp','direct','regional','gain_vs_direct','wins_vs_direct',
                'uniform','gain_vs_uniform','wins_vs_uniform'])
    w.writerows(rows)
d=[r[7] for r in rows if r[7]!='']
assert len(d)==9 and min(d)>0 and len(rows)==48
# Three models have same-mean controls at three common rates. These are not in Table I.
assert set(paired)==dev and all(len(v)==len(d) for v in paired.values())
x=[fmean(paired[i]) for i in sorted(dev)]
assert abs(fmean(x)-fmean(d))<1e-12
rng=Random(20261214)
ci=quantiles([fmean(rng.choices(x,k=len(x))) for _ in range(10000)],n=1000,method='inclusive')
print("Regional gain, 95% paired percentile interval, number of positive images",
      fmean(x),ci[24],ci[974],sum(z>0 for z in x))
with (here/'paired_gains.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','mean_gain_vs_uniform_9_conditions'])
    w.writerows(zip(sorted(dev),x))
(here.parent/'figures/transfer_rows.tex').write_text('% Generated from full-precision per-image LPIPS by analysis/results.py\n'+r'\newcommand{\TransferRows}{%'+'\n'+'\n'.join(tex)+'\n}\n')
cells=defaultdict(list)
for row in records(here/'ac_cells.csv'):
    k=float(row['bpp']),row['id']
    cells[k].append(100*int(row['changed'])/int(row['total']))
assert len(cells)==320
for r in sorted({r for r,i in cells}):
    dec=[quantiles(cells[r,i],n=10,method='inclusive') for i in sorted(dev)]
    print('AC',r,'mean P10, P50, P90 (%)',*[round(mean(x[j] for x in dec),4) for j in (0,4,8)])
