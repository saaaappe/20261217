import json
import random
import zipfile
from pathlib import Path
from PIL import Image, features
from common import ROOT, OLD, RUN, now, save_json, sha


def main():
    if (ROOT/'configs/protocol.json').exists():
        raise RuntimeError('Already prepared; use pipeline.py to resume. Do not change the frozen split.')
    uploads = ROOT/'incoming/DIV2K_train'
    archive_hashes = {}
    for name in ['DIV2K_train_HR.zip', 'DIV2K_train_LR_bicubic_X4.zip']:
        path = uploads/name
        archive_hashes[name] = sha(path)
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                dest = (ROOT/'data'/member.filename).resolve()
                assert dest.is_relative_to((ROOT/'data').resolve())
            z.extractall(ROOT/'data')
    ids = [f'{i:04d}' for i in range(1, 801)]
    random.Random(20261106).shuffle(ids)
    rows = []
    for order, ident in enumerate(ids):
        lr = ROOT/f'data/DIV2K_train_LR_bicubic/X4/{ident}x4.png'
        hr = ROOT/f'data/DIV2K_train_HR/{ident}.png'
        with Image.open(lr) as a, Image.open(hr) as b:
            a.load(); b.load()
            assert b.size == (a.width*4, a.height*4)
            w, h = b.size
        rows.append(dict(id=ident, split='dev' if order < 80 else 'train',
                         lr=str(lr.relative_to(ROOT)), hr=str(hr.relative_to(ROOT)),
                         sr=f'runs/step1/sr/{ident}x4.png', width=w, height=h))
        dest = ROOT/f'data/sr_shard{order%2}/{ident}x4.png'
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(lr)
    save_json(ROOT/'configs/manifest.json', rows)
    save_json(ROOT/'configs/protocol.json', dict(
        version=1, created=now(), seed=20261106, train=720, dev=80,
        test='No DIV2K validation images used; 60 reserved round1 images remain unopened.',
        scope='LR-only budget-conditioned regional OUTPUT blending controller; frozen ODTSR.',
        targets_bpp=[.4541, 1.1334], alphas=[0, .25, .5, .75, 1], grid_hr=256,
        smooth_sigma_hr=16, smooth_mode='nearest', smooth_truncate=3,
        teacher='Five uniform-alpha whole-image JPEG curves; spatial LPIPS cost per 256px cell, linearly interpolated between real bpp brackets. No extrapolation; exclude source-rate when any action has no bracket. This is an independent-region surrogate, not a joint regional oracle.',
        inference='LR RGB and target bpp only. Softmax expectation gives alpha in [0,1]. Repeat grid and Gaussian smooth; Y=round(B+alpha*(S-B)).',
        loss='Area-weighted soft-target cross entropy (cost temperature .02) + .01 TV(alpha)',
        optimizer='AdamW lr=.0002 weight_decay=.0001, grad_accum=8, clip=1, cosine decay',
        epochs=30, validate_every=10, checkpoint_selection='Mean full-image actual-JPEG LPIPS interpolated in bpp over dev, equal weighting of budgets and sources; unbracketed outputs assigned score 1.0 and reported. Primary scientific comparisons additionally require common feasible sets.',
        baselines=['B', 'S', 'fixed .5 low/.75 mid from round1', 'per-image spatial-mean predicted alpha'],
        jpeg=dict(subsampling=0,optimize=False,progressive=False,pillow=Image.__version__,libjpeg=features.version('jpg')),
        sr=dict(seed=42,cfg=1,fidelity=1,align='wavelet',tile_latent=64,stride_latent=48,mode='existing layer-wise CPU offload'),
        archive_sha256=archive_hashes, manifest_sha256=sha(ROOT/'configs/manifest.json'),
        generator_checkpoint_sha256=sha(OLD/'models/ODTSR/weight.pth')))
    print('PREPARED 720 train / 80 dev; 800 decoded and aligned pairs', flush=True)


if __name__ == '__main__':
    main()
