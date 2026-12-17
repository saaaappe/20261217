"""Supplement Step1 with pre-JPEG LPIPS and paired compression degradation.

CPU FP32 pre-JPEG measurements; post-JPEG scores retain the original GPU,
common-target-bpp interpolation used in the published Step1 table.
"""
import concurrent.futures as cf
import csv
import multiprocessing as mp
import os
import lpips
from common import *

OUT=RUN/'compression_loss_supplement'
METRIC=None


def init_worker():
    global METRIC
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(4)
    METRIC=lpips.LPIPS(net='alex',version='0.1',spatial=False).eval()
    METRIC.requires_grad_(False)


@torch.inference_mode()
def one(row):
    lr,gt,b,s=assets(row)
    gt_t=tensor(gt)[None]*2-1
    gt_features=[lpips.normalize_tensor(x) for x in METRIC.net(METRIC.scaling_layer(gt_t))]
    def score(im):
        outputs=METRIC.net(METRIC.scaling_layer(tensor(im)[None]*2-1))
        value=sum(METRIC.lins[k]((lpips.normalize_tensor(outputs[k])-gt_features[k])**2).mean((2,3),keepdim=True)
                  for k in range(METRIC.L))
        result=float(value.item())
        assert math.isfinite(result)
        return result
    sr_score=score(s)
    direct=float(METRIC(tensor(s)[None]*2-1,gt_t).item())
    assert abs(direct-sr_score)<2e-7
    records=[]
    for rate in RATES:
        folder=RUN/f"dev/best/images/{row['id']}/{rate}"
        grid=np.load(folder/'alpha_grid.npy')
        full=alpha_map(grid,gt.width,gt.height)
        uniform=blend(b,s,float(full.mean()))
        regional=rgb(folder/'blend.png')
        assert regional.size==gt.size
        assert np.array_equal(np.asarray(regional),np.asarray(blend(b,s,full)))
        for method,value in [('S',sr_score),('predicted_uniform',score(uniform)),('controller',score(regional))]:
            records.append(dict(id=row['id'],target=rate,method=method,pre_lpips=value))
    save_json(OUT/f"sources/{row['id']}.json",dict(records=records,
              standard_cached_max_difference=abs(direct-sr_score),sr_sha256=sha(ROOT/row['sr'])))
    return row['id']


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[r for r in manifest() if r['split']=='dev']
    assert len(rows)==80
    post=json.loads((RUN/'dev/best/metrics.json').read_text())
    post_sha=sha(RUN/'dev/best/metrics.json')
    protocol=dict(created=now(),source_count=80,manifest_sha256=sha(ROOT/'configs/manifest.json'),
                  post_metrics_sha256=post_sha,methods=['S','predicted_uniform','controller'],
                  metric='LPIPS-Alex v0.1, standard non-spatial full RGB image in [-1,1]',
                  pre_backend='CPU float32; cached normalized GT features, checked against standard LPIPS for each source',
                  post_backend='Original Step1 GPU scores, linear interpolation in actual bpp; unchanged',
                  delta='Original interpolated post-JPEG LPIPS minus own-method pre-JPEG LPIPS; source equal weights',
                  note='Mixed CPU pre/GPU post arithmetic; original teacher audit found CPU/GPU LPIPS differences up to about 0.00044. No claim of backend-identical six-decimal precision.')
    if not (OUT/'protocol.json').exists():save_json(OUT/'protocol.json',protocol)
    existing=json.loads((OUT/'protocol.json').read_text())
    assert existing['post_metrics_sha256']==post_sha
    pending=[r for r in rows if not (OUT/f"sources/{r['id']}.json").exists()]
    with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
        jobs={pool.submit(one,row):row for row in pending}
        completed=80-len(pending)
        for f in cf.as_completed(jobs):
            ident=f.result();completed+=1
            print(f'PRE_LPIPS_COMPLETE {completed}/80 {ident}',flush=True)
    post_index={(r['id'],r['target'],r['method']):r for r in post}
    records=[];max_diff=0.
    for row in rows:
        source=json.loads((OUT/f"sources/{row['id']}.json").read_text())
        max_diff=max(max_diff,source['standard_cached_max_difference'])
        for r in source['records']:
            p=post_index[r['id'],r['target'],r['method']]
            records.append(dict(**r,post_lpips=p['interp_lpips'],delta_lpips=p['interp_lpips']-r['pre_lpips']))
    assert len(records)==480
    summary=[]
    for method in ['S','predicted_uniform','controller']:
        for rate in RATES:
            group=[r for r in records if r['method']==method and r['target']==rate]
            assert len(group)==80
            summary.append(dict(method=method,target=rate,n=80,
                        pre_lpips=float(np.mean([r['pre_lpips'] for r in group])),
                        post_lpips=float(np.mean([r['post_lpips'] for r in group])),
                        delta_lpips=float(np.mean([r['delta_lpips'] for r in group]))))
    save_json(OUT/'per_source.json',records)
    save_json(OUT/'summary.json',dict(time=now(),summary=summary,
              standard_cached_max_difference=max_diff,post_metrics_sha256=post_sha))
    for filename,data in [('per_source.csv',records),('summary.csv',summary)]:
        with (OUT/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
