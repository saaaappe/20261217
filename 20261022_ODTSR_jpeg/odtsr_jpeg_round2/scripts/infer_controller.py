"""Predict grid and full alpha map from LR + rate only; optionally blend cached SR."""
import argparse
from common import *


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--lr',required=True)
    p.add_argument('--bpp',type=float,required=True,choices=RATES)
    p.add_argument('--out',required=True)
    p.add_argument('--sr')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    model=Controller().to(a.device).eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model'])
    lr=rgb(a.lr)
    with torch.inference_mode():
        _,alpha=model(tensor(lr)[None].to(a.device),a.bpp)
    grid=alpha[0].cpu().numpy()
    full=alpha_map(grid,lr.width*4,lr.height*4)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    np.save(out/'alpha_grid.npy',grid)
    np.save(out/'alpha_full.npy',full)
    Image.fromarray(np.rint(full*255).astype(np.uint8)).save(out/'alpha.png')
    if a.sr:
        sr=rgb(a.sr)
        assert sr.size==(lr.width*4,lr.height*4)
        blend(lr.resize(sr.size,Image.Resampling.BICUBIC),sr,full).save(out/'blend.png')


if __name__=='__main__':
    main()
