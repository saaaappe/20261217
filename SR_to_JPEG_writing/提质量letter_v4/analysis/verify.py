"""Read archived measurements only. Run with Python 3.10+ from any directory.
Optionally pass the path to odtsr_jpeg_round2. No model or held-out set is read.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

root = (Path(sys.argv[1]) if len(sys.argv) > 1 else
        Path(__file__).resolve().parents[3] / "20261022_ODTSR_jpeg/odtsr_jpeg_round2")
runs = root / "runs"
first = runs / "区域控制器稳定性-第一步"
second = runs / "区域控制器稳定性-第二步"
last = runs / "区域控制器稳定性-第三步"
other = runs / "backbone_quality"
manifest = json.loads((root / "configs/manifest.json").read_text())
dev = {r['id'] for r in manifest if r['split']=='dev'}
assert len(dev)==80 and sum(r['split']=='train' for r in manifest)==720

def read(path):
    with path.open(encoding="utf-8-sig",newline='') as f:
        return list(csv.DictReader(f))

def group(rows,rate,field='target_bpp',idkey='source_id'):
    items = [r for r in rows if float(r[field])==rate]
    assert len(items)==80 and {r[idkey] for r in items}==dev
    return sorted(items,key=lambda r:r[idkey])

def avg(rows,field):
    return mean(float(row[field]) for row in rows)

def same(a,b):
    assert abs(float(a)-float(b))<1e-10,(a,b)

def report(*args):
    print(' '.join(f'{x:.7f}' if isinstance(x,float) else str(x) for x in args))

curve=read(last/'bpp_curve/per_source.csv')
direct=[r for r in read(runs/'quant_rd_v1/metrics.csv') if r['method']=='ODTSR']
rates=sorted({float(row['target_bpp']) for row in curve})
assert len(rates)==8 and len(curve)==len(direct)==640
print("ODTSR   target raw direct proposed gain wins  wins-vs-raw  direct-QF proposed-QF  higher-QF  actual-bpp actual-LPIPS strict-n strict-gain")
for rate in rates:
    rows=group(curve,rate)
    orig=group(direct,rate,'target','id')
    strict=[]
    for a,b in zip(orig,rows):
        same(a['interp_lpips'],b['odtsr_jpeg_interp_lpips'])
        low,high=json.loads(b['bracket_bpp'])
        assert low<=rate<=high and abs(float(b['alpha_mean_drift']))<5e-7
        if max(abs(float(x['bpp'])-rate) for x in (a,b))<=.02*rate and abs(float(a['bpp'])-float(b['bpp']))<=.02*rate:
            strict.append(float(a['lpips'])-float(b['lpips']))
    a,b=avg(orig,'interp_lpips'),avg(rows,'interp_lpips')
    report("ODTSR",rate,avg(rows,'odtsr_uncompressed_lpips'),a,b,a-b,
           sum(float(x["odtsr_jpeg_interp_lpips"])>float(x["interp_lpips"]) for x in rows),
           sum(float(x["odtsr_uncompressed_lpips"])>float(x["interp_lpips"]) for x in rows),
           avg(orig,'quality'),avg(rows,'quality'),
           sum(int(x['quality'])>int(y['quality']) for x,y in zip(rows,orig)),
           avg(rows,'bpp'),avg(rows,'lpips'),len(strict),mean(strict))

print("target uniform local proposed spatial-gain wins strict-n strict-gain mean-alpha")
loc=[r for r in read(first/'per_source.csv') if float(r['lambda_value'])==1]
raw=[r for r in read(second/'per_source.csv') if r['method']=='uniform']
for row in read(last/'summary.csv'):
    rate=float(row['target_bpp'])
    data=group(read(last/'per_source.csv'),rate)
    base=group(raw,rate)
    local=group(loc,rate)
    strict=[]
    for a,b,c in zip(base,data,local):
        same(a['lpips'],b['uniform_lpips'])
        same(a['lpips'],c['uniform_interp_lpips'])
        same(float(a['lpips'])-float(b['interp_lpips']),b['gain_vs_uniform'])
        if max(abs(float(a['actual_bpp'])-rate),abs(float(b['bpp'])-rate),
               abs(float(a['actual_bpp'])-float(b['bpp'])))<=.02*rate:
            strict.append(float(a['actual_lpips'])-float(b['lpips']))
    same(avg(data,'gain_vs_uniform'),row['gain_vs_uniform'])
    same(mean(strict),row['strict_mean_gain'])
    report(rate,avg(base,'lpips'),avg(local,'interp_lpips'),avg(data,'interp_lpips'),
           avg(data,'gain_vs_uniform'),sum(float(x['gain_vs_uniform'])>0 for x in data),
           len(strict),mean(strict),avg(local,'alpha_mean'))

scan=read(first/'0.4541bpp_正lambda四倍细分/summary.csv')
assert len(scan)==17
best=max(scan,key=lambda x:float(x['mean_gain']))
report("Best shrinkage at low rate",best['lambda_value'],float(best['mean_gain']))
for rate in (rates[0],rates[-1]):
    ab={r["method"]:float(r["mean_lpips"]) for r in read(root/'reports/quant_input_ablation_v1_assets/quality_summary.csv') if float(r['target'])==rate}
    report("Fixed, RGB uniform, uniform, local gain from quantization",rate,ab["fixed_alpha"],ab["rgb_budget_mean"],ab["rgb_budget_quant_mean"],ab['rgb_budget']-ab['rgb_budget_quant'])
    diff=[]
    for ident in sorted(dev):
        rec=json.loads((runs/'step1/labels'/f'{ident}.json').read_text())
        curves={float(c['alpha']):c['rates'] for c in rec['encodes'] if c['rates']}
        q=[min(range(1,101),key=lambda i:abs(curves[alpha][str(i)]-rate)) for alpha in (0.,1.)]
        diff.append(q[0]-q[1])
    report("Nearest QF for B minus S, median, #nonzero",rate,median(diff),sum(v!=0 for v in diff))

print("Transfer   raw direct proposed mean-gain min-gain max-gain")
for model in ('tsd_sr','codsr','pisa_sr','freqortho_sr','fidesr'):
    rows=read(other/model/'evaluation/per_source.csv')
    assert len(rows)==640
    for x in rows:
        same(float(x['lpips_jpeg_wo_cnn'])-float(x['lpips_jpeg_w_cnn']),x['delta2_lpips'])
    gains=[avg(group(rows,r),'delta2_lpips') for r in rates]
    report(model,avg(rows,'lpips_sr'),avg(rows,'lpips_jpeg_wo_cnn'),
           avg(rows,'lpips_jpeg_w_cnn'),mean(gains),min(gains),max(gains))

diag=other/'transfer_diagnosis'
for model in ('tsd_sr','pisa_sr'):
    rows=group([r for r in read(diag/'held_q_per_source.csv') if r['model']==model],.65,'bpp')
    for r in rows:
        same(float(r['fixed_q_gain'])+float(r['rate_restore_gain']),r['total_gain'])
    report(model,'held bpp, fixed gain, restored gain, total',
           *(avg(rows,k) for k in ('held_q_bpp','fixed_q_gain','rate_restore_gain','total_gain')))

for ident,rate in [('0496',.65),('0517',.75)]:
    path=last/'bpp_curve/moderate_cases'
    info=json.loads(next(path.glob(ident+'_qf*.json')).read_text())
    data=next(path.glob(ident+'_qf*.jpg')).read_bytes()
    assert hashlib.sha256(data).hexdigest()==info['payload_sha256']
    same(8*len(data)/(info['size'][0]*info['size'][1]),info['bpp'])
    i=sorted(dev).index(ident)
    a,b=group(direct,rate,'target','id')[i],group(curve,rate)[i]
    same(info['score']['cnn_ii_jpeg']['alex'],b['lpips'])
    same(info['score']['odtsr']['alex'],b['odtsr_uncompressed_lpips'])
    report(ident,'QF, bpp, LPIPS for each JPEG',a['quality'],float(a['bpp']),float(a['lpips']),
           b['quality'],float(b['bpp']),float(b['lpips']),'before JPEG',info['score']['odtsr']['alex'],info['score']['cnn_ii_pre']['alex'])

# Check the 0152 example against both the JPEG audit and the RD records.
local = Path(__file__).resolve().parent
fig = local.parent / 'figures'
path = last / 'bpp_curve'
assert read(path/'summary.csv') == read(local/'curve.csv')
audit = json.loads((local/'0152_audit.json').read_text())
assert audit == json.loads((path/'0152_audit/audit.json').read_text())
assert hashlib.sha256((path/'example.jpg').read_bytes()).hexdigest() == audit['jpeg_sha256']
sample = audit['direct_metrics']
for kind, filename in [('hr', 'data/DIV2K_train_HR/0152.png'), ('sr', 'runs/step1/sr/0152x4.png')]:
    assert hashlib.sha256((root/filename).read_bytes()).hexdigest() == audit['input_sha256'][kind]
plate = (fig/'crops.tex').read_text()
for ident, rate in [('0152',.4541),('0496',.65),('0517',.75)]:
    i = sorted(dev).index(ident)
    a, b = group(direct,rate,'target','id')[i], group(curve,rate)[i]
    scores = [float(v) for v in (b['odtsr_uncompressed_lpips'],a['lpips'],b['lpips'])]
    assert scores[2] < scores[0] < scores[1]
    assert ('\\sampleline{' + ident + '}' + ''.join('{%.3f}' % v for v in scores)
            + '{%.2f}' % rate) in plate
    if ident == '0152':
        for s, name in zip(scores, ['ODTSR','ODTSR + JPEG','Saved JPEG']):
            same(s, sample[name]['lpips'])
        same(a['bpp'],sample['ODTSR + JPEG']['bpp'])
        same(b['bpp'],sample['Saved JPEG']['bpp'])
    report('Fig. 1',ident, float(a['bpp']), float(b['bpp']), *scores)

# The separate example is from round 1. It does not enter any development mean.
roi = read(local/'0805_roi.csv')
assert '0805' not in dev
original = root.parent/'odtsr_jpeg_round1/runs/main/metric_parts/0805_roi.csv'
if original.is_file():
    assert read(original) == roi
response = (fig/'response.tex').read_text().replace(r'\textminus{}', '-')
for rate in (.4541, 1.1334):
    pairs = {r['roi_id']:r for r in roi if float(r['target_bpp'])==rate}
    fur, edge = pairs['0805_fur'], pairs['0805_edge']
    for r in (fur, edge):
        for phase in ('pre', 'post'):
            same(float(r['lpips_b_'+phase])-float(r['lpips_s_'+phase]),r['u_'+phase])
    for phase in ('pre', 'post'):
        gains = [float(r['u_'+phase]) for r in (fur,edge)]
        assert '/'.join('{%+.3f}' % v for v in gains) in response
    report('Fig. 4(a)',rate,*gains)

# Interpolated LPIPS belongs to the curve. Fig. 1 reports actual files.
raw_mean = avg(group(curve,rates[0]),'odtsr_uncompressed_lpips')
plot = (fig/'curve.tex').read_text()
assert f'{raw_mean:.7f}'.lstrip('0') in plot
below = []
for rate in rates:
    rows = group(curve,rate)
    same(avg(rows,'odtsr_uncompressed_lpips'),raw_mean)
    for name in ('odtsr_jpeg_interp_lpips', 'interp_lpips'):
        value = avg(rows,name)
        assert '(%s,%s)' % (str(rate).lstrip('0'), f'{value:.7f}'.lstrip('0')) in plot
    if value < raw_mean:
        below.append(rate)
assert below == [.85,.95,1.05,1.1334]
assert sum(float(r['interp_lpips']) < float(r['odtsr_uncompressed_lpips'])
           for r in group(curve,.85)) == 37
report('Fig. 5 first tested rate below uncoded ODTSR',below[0],avg(group(curve,below[0]),'interp_lpips'),raw_mean)
