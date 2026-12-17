"""Export the selected Figure 1 crops at native size in lossless PNG form."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import replay_psnr as replay

OLD = [("0152", .4541, 220, 1000, 320, 240), ("0496", .65, 660, 408, 220, 158),
       ("0517", .75, 744, 484, 240, 172)]
NEW = [("0465", .95, 1008, 192, 240, 176), ("0185", 1.05, 544, 672, 240, 176),
       ("0696", 1.05, 128, 1376, 240, 176)]
NAMES = ["HR", "ODTSR", "Direct JPEG", "Ours + JPEG"]
SUFFIXES = ["ref", "sr", "direct", "ours"]
INK = "#223549"
ACCENT = "#9f321b"
FONT_DIR = Path("/usr/share/fonts/truetype/msttcorefonts")
REGULAR = ImageFont.truetype(str(FONT_DIR / "Times_New_Roman.ttf"),17)
SMALL = ImageFont.truetype(str(FONT_DIR / "Times_New_Roman.ttf"),13)
BOLD = ImageFont.truetype(str(FONT_DIR / "Times_New_Roman_Bold.ttf"),18)
TITLE = ImageFont.truetype(str(FONT_DIR / "Times_New_Roman_Bold.ttf"),22)


def draw_case(images, row_scores, row, column_width):
    ident, rate, *_ = row
    gap, margin = 10, 14
    panel_width = 4*column_width + 3*gap + 2*margin
    panel_height = images[0].height+123
    canvas = Image.new("RGB",(panel_width,panel_height),"white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin,9), f"{ident}   ·   Target {rate:g} bpp", font=TITLE, fill=INK)
    draw.line((margin,39,panel_width-margin,39), fill="#c2ccd5", width=1)
    for i,(img,data) in enumerate(zip(images,row_scores)):
        x = margin+i*(column_width+gap)
        mid = x+column_width/2
        color = ACCENT if i==3 else INK
        draw.text((mid,55),NAMES[i],font=BOLD,fill=color,anchor="mm")
        image_top=70
        left=x+(column_width-img.width)//2
        canvas.paste(img,(left,image_top))
        y=image_top+img.height+10
        if i:
            score = data["crop_rgb_psnr_db"]
            draw.text((mid,y),f"PSNR {score:.2f} dB",font=REGULAR,fill=color,anchor="mt")
            actual = data["actual_bpp"]
            bpp = f"  ·  {actual:.4f} bpp" if actual is not None else ""
            draw.text((mid,y+22),f"Full-image LPIPS {data['full_lpips']:.3f}"+bpp,
                      font=SMALL,fill=INK,anchor="mt")
        # Verify every displayed patch is the original crop, without resampling.
        assert np.array_equal(np.asarray(canvas.crop((left,image_top,left+img.width,image_top+img.height))),
                              np.asarray(img))
    return canvas


def load_case(case, kind, project, manuscript, manifest, archived, metric):
    ident, rate, x, y, w, h = case
    saved = next(r for r in archived[ident] if r["target_bpp"]==rate)
    lr, gt, base, sr = replay.common.assets(manifest[ident])
    if kind=="old":
        folder = project / replay.THIRD / "bpp_curve"
        actual_file = folder/"example.jpg" if ident=="0152" else folder/"moderate_cases"/f"{ident}_qf{int(saved['w_cnn_quality'])}.jpg"
        assert 8*actual_file.stat().st_size/(gt.width*gt.height)==saved["w_cnn_bpp"]
        ours = replay.common.rgb(actual_file)
    else:
        (alpha,) = replay.maps(lr,base,ident,[rate])
        ours = replay.decode(replay.common.blend(base,sr,alpha),saved["w_cnn_quality"],saved["w_cnn_bpp"])
    direct = replay.decode(sr,saved["wo_cnn_quality"],saved["wo_cnn_bpp"])
    metric.set_gt(gt)
    lpips = [0., *(metric.score(im) for im in (sr,direct,ours))]
    expected = [0.,saved["lpips_sr"],saved["wo_cnn_lpips"],saved["w_cnn_lpips"]]
    assert max(abs(a-b) for a,b in zip(lpips,expected))<2e-6,(ident,lpips,expected)
    if kind=="new":
        assert lpips[3] < min(lpips[1:3])
    panels = [p.crop((x,y,x+w,y+h)) for p in [gt,sr,direct,ours]]
    if kind=="old":
        for image,suffix in zip(panels,SUFFIXES):
            old = replay.common.rgb(manuscript/"figures"/f"{ident}-{suffix}.png")
            assert np.array_equal(np.asarray(old),np.asarray(image)), (ident,suffix)
    ref = np.asarray(panels[0],dtype=np.int16)
    metric.set_gt(panels[0])
    scores = [dict(version=kind, source_id=ident, target_bpp=rate, x=x,y=y,width=w,height=h,
                   panel=name, actual_bpp=actual, crop_rgb_psnr_db=replay.psnr(ref,panel),
                   full_lpips=value,crop_lpips=0. if not i else metric.score(panel))
              for i,(panel,name,value,actual) in enumerate(
                  zip(panels,NAMES,lpips,(None,None,saved["wo_cnn_bpp"],saved["w_cnn_bpp"])))]
    if kind=="new":
        assert scores[3]["crop_rgb_psnr_db"] > max(r["crop_rgb_psnr_db"] for r in scores[1:3])
        assert scores[3]["crop_lpips"] < min(r["crop_lpips"] for r in scores[1:3])
    return panels,scores


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    project=args.project.resolve()
    manuscript=Path(__file__).resolve().parents[1]
    args.output.mkdir(exist_ok=True)
    replay.init(project,["odtsr"])
    from diagnose_teacher import CachedLPIPS
    metric=CachedLPIPS()
    rows={r["id"]:r for r in replay.common.manifest() if r["split"]=="dev"}
    summary=[]
    with ZipFile(args.output.parent/"Figure1_old_new_PSNR.zip","w",ZIP_DEFLATED) as archive:
        for kind,cases in (("old",OLD),("new",NEW)):
            group=[]
            column_width=max(case[-2] for case in cases)
            for case in cases:
                images,scores=load_case(case,kind,project,manuscript,rows,replay.odtsr,metric)
                summary.extend(scores)
                canvas=draw_case(images,scores,case,column_width)
                path=args.output/f"Figure1_{kind}_{case[0]}.png"
                canvas.save(path,compress_level=9)
                archive.write(path,f"{kind}/{path.name}")
                group.append(canvas)
            composite=Image.new("RGB",(group[0].width,sum(c.height for c in group)+8),"white")
            top=0
            for canvas in group:
                composite.paste(canvas,(0,top))
                top+=canvas.height+4
            path=args.output/f"Figure1_{kind}.png"
            composite.save(path,compress_level=9)
            archive.write(path,f"{kind}/{path.name}")
    with (args.output.parent/"Figure1_scores.csv").open("w",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
