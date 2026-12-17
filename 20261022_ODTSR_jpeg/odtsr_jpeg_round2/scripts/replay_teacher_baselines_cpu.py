"""Replay saved CNN outputs on CPU LPIPS, without regenerating predictions.

Reuse original exhaustive JPEG selections only after byte/rate verification.
This removes CPU/GPU metric backend differences from teacher-vs-student pairs.
"""
import concurrent.futures as cf
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

import diagnose_teacher as diag
from common import ROOT, RUN, RATES, assets, alpha_map, blend, rgb, manifest, save_json, sha, now


def one(row):
    _,gt,b,s=assets(row)
    diag.METRIC.set_gt(gt)
    original=json.loads((RUN/'dev/best/metrics.json').read_text())
    records=[]
    for rate in RATES:
        folder=RUN/f"dev/best/images/{row['id']}/{rate}"
        grid=np.load(folder/'alpha_grid.npy')
        spatial=alpha_map(grid,gt.width,gt.height)
        saved=rgb(folder/'blend.png')
        reconstructed=blend(b,s,spatial)
        assert np.array_equal(np.asarray(saved),np.asarray(reconstructed)),row['id']
        images=dict(controller=saved,predicted_uniform=blend(b,s,float(spatial.mean())))
        for method,im in images.items():
            old=next(r for r in original if r['id']==row['id'] and r['target']==rate and r['method']==method)
            enc=diag.Encodes(im)
            lo,hi,w=old['bracket']
            low=enc.rate(lo);high=enc.rate(hi)
            actual_w=(rate-low)/(high-low) if high != low else 0.
            assert abs(w-actual_w)<1e-12
            q=old['quality'];assert enc.rate(q)==old['bpp']
            result=dict(old)
            result.update(lpips=enc.score(q),interp_lpips=(1-w)*enc.score(lo)+w*enc.score(hi),metric_backend='CPU')
            records.append(result)
    return records


def main():
    protocol=json.loads((ROOT/'configs/teacher_diagnostic_v1.json').read_text())
    rows=[r for r in manifest() if r['id'] in protocol['direct_ids']]
    results=[]
    with cf.ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=diag.init_worker) as pool:
        for batch in pool.map(one,rows):
            results.extend(batch)
            print('CPU_REPLAY',batch[0]['id'],flush=True)
    save_json(diag.OUT/'cpu_baselines.json',results)
    changes=[]
    for name,expected in protocol['protected_sha256'].items():
        actual=sha(ROOT/name)
        if actual!=expected:
            changes.append(dict(path=name,expected=expected,actual=actual,documentation_only=name.startswith('reports/') and name.endswith('.md')))
    non_document=[r for r in changes if not r['documentation_only']]
    assert not non_document,non_document
    save_json(diag.OUT/'protected_verified.json',dict(time=now(),files=len(protocol['protected_sha256']),
              changed=changes,data_code_model_unchanged=True,
              note='Original training report text changed during background execution. Frozen hashes retained; no input, model, data or diagnostic code changed. Do not overwrite the edited document.'))
    print('CPU_BASELINES_COMPLETE',flush=True)


if __name__=='__main__':main()
