"""Read-only diagnostic on development images. Requires Pillow, g++ and libjpeg-dev.
Run python3 analysis/measure_ac.py [odtsr_jpeg_round2] from the letter folder.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv, hashlib, json, statistics, subprocess, sys, tempfile
from PIL import Image

here=Path(__file__).resolve().parent
root=(Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[2]/'20261022_ODTSR_jpeg/odtsr_jpeg_round2')
dev=[r for r in json.loads((root/'configs/manifest.json').read_text()) if r['split']=='dev']
assert len(dev)==80
with (root/'runs/区域控制器稳定性-第一步/per_source.csv').open() as f:
    ctr=[r for r in csv.DictReader(f) if float(r['lambda_value'])==0]
assert len(ctr)==320
denom=32*32*63
def measure(im):
    ident=im['id']
    meta=json.loads((root/f'runs/step1/labels/{ident}.json').read_text())
    assert hashlib.sha256((root/im['sr']).read_bytes()).hexdigest()==meta['sr_sha256']
    with Image.open(root/im['sr']) as image:
        w,h=image.size
        sr=image.convert('RGB').tobytes()
    with Image.open(root/im['lr']) as image:
        assert (w,h)==(image.width*4,image.height*4)
        base=image.convert('RGB').resize((w,h),getattr(Image,'Resampling',Image).BICUBIC).tobytes()
    result=[]
    for row in ctr:
        if row['source_id']!=ident: continue
        mu,q=row['alpha_mean'],row['quality']
        data=subprocess.check_output([exe,str(w),str(h),q,mu],input=base+sr)
        n0,n1,*changes=map(int,data.split())
        assert len(changes)==(w//256)*(h//256) and max(changes)<=denom
        assert round(float(row['bpp'])*w*h/8)==n0,(ident,mu,q,n0,round(float(row['bpp'])*w*h/8))
        for j,c in enumerate(changes):
            result.append((ident,row['target_bpp'],mu,q,n0,n1,j%(w//256),j//(w//256),c,denom))
    return result

with tempfile.TemporaryDirectory() as path:
    exe=Path(path)/'probe'
    subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17',here/'measure_ac.cpp','-ljpeg','-o',exe],check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=[v for result in pool.map(measure,dev) for v in result]
with (here/'ac_cells.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['id','bpp','mu','qf','baseline_bytes','perturbed_bytes','col','row','changed','total'])
    writer.writerows(rows)
print('Verified 320 original JPEG sizes and measured',len(rows),'complete cell-rate observations')
for rate in sorted({r[1] for r in rows}):
    vals=[[r[-2]/denom*100 for r in rows if r[0]==im['id'] and r[1]==rate] for im in dev]
    deciles=[statistics.quantiles(v,n=10,method='inclusive') for v in vals]
    print('bpp, mean within-image P10/P50/P90 (%)',rate,*[statistics.mean(d[i] for d in deciles) for i in (0,4,8)])
