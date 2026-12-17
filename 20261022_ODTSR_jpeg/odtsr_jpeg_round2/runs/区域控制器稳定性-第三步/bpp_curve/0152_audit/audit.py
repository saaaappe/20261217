"""Audit the LPIPS gain of the saved 0152 experiment at 0.4541 bpp."""

import hashlib
import io
from pathlib import Path
import sys

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, JpegImagePlugin
from scipy.ndimage import gaussian_filter
import torch

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parents[3] / "scripts"))

import evaluate_regional_transfer_rd as rd
from collect_regional_transfer_teacher import previous, read
from common import ROOT, assets, blend, encode, manifest, save_json, sha


RATE = 0.4541
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
CAPS = [(175, 105), (202, 96), (199, 82), (187, 66), (190, 44), (207, 25), (233, 19),
        (254, 23), (273, 35), (280, 52), (275, 77), (269, 92), (282, 98), (296, 109),
        (312, 113), (328, 111), (349, 121), (360, 134), (367, 158), (357, 171), (335, 182),
        (321, 184), (325, 197), (325, 217), (312, 232), (293, 244), (269, 246), (245, 237),
        (229, 223), (210, 211), (194, 213), (176, 213), (157, 208), (142, 199), (127, 190),
        (116, 176), (111, 162), (109, 142), (116, 127), (133, 116), (153, 108)]


def rgb_array(image):
    return np.asarray(image, dtype=np.float32)


def as_tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0) / 255.0 * 2 - 1


def decoded(payload):
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


def layer_maps(metric, tensor, ref_features):
    features = metric.net(metric.scaling_layer(tensor))
    return [lin((lpips.normalize_tensor(x) - y).square())[0, 0].numpy()
            for lin, x, y in zip(metric.lins, features, ref_features)]


def native_centers(metric):
    offset, stride = 0, 1
    for i in range(1, 6):
        for layer in getattr(metric.net, f"slice{i}"):
            if isinstance(layer, (torch.nn.Conv2d, torch.nn.MaxPool2d)):
                scalar = lambda x: x[0] if isinstance(x, tuple) else x
                offset += ((scalar(layer.kernel_size) - 1) / 2 - scalar(layer.padding)) * stride
                stride *= scalar(layer.stride)
        yield offset, stride


def spatial_breakdown(gains, metric, shape, cap_polygon):
    h, w = shape
    mask_img = Image.new("1", (w, h))
    ImageDraw.Draw(mask_img).polygon(cap_polygon, fill=1)
    mask = np.asarray(mask_img)
    grid = np.zeros((6, 8))
    cap_gain = 0.0
    for diff, (offset, stride) in zip(gains, native_centers(metric)):
        y = (offset + stride * np.arange(diff.shape[0])).astype(int)
        x = (offset + stride * np.arange(diff.shape[1])).astype(int)
        weighted = diff.astype(np.float64) / diff.size
        cap_gain += weighted[mask[np.ix_(y, x)]].sum()
        indices = (y[:, None] * 6 // h) * 8 + x[None, :] * 8 // w
        grid += np.bincount(indices.ravel(), weights=weighted.ravel(), minlength=48).reshape(6, 8)
    return grid, float(cap_gain), float(mask.mean())


def rmse(array):
    return float(np.sqrt(np.mean(array ** 2, dtype=np.float64)))


def gaussian(array, sigma):
    return gaussian_filter(array, (sigma, sigma, 0) if array.ndim == 3 else sigma, mode="reflect")


def save_plot(images, polygon, grid, width, height):
    fig = plt.figure(figsize=(12, 8.2), layout="constrained")
    layout = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1])
    whole = fig.add_subplot(layout[0, :2])
    heatmap = fig.add_subplot(layout[0, 2:])
    extent = (0, width, height, 0)
    whole.imshow(images["GT"], extent=extent)
    whole.set_title("Ground truth and detail crops", fontsize=11)
    heatmap.imshow(images["GT"], extent=extent)
    limit = np.abs(grid).max() * 1000
    overlay = heatmap.imshow(grid * 1000, cmap="coolwarm", interpolation="nearest", alpha=.64,
                            norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), extent=extent)
    closed = np.array([*polygon, polygon[0]])
    heatmap.plot(closed[:, 0], closed[:, 1], color="#6ddaff", lw=1)
    heatmap.set_title("LPIPS gain vs. raw ODTSR", fontsize=11)
    scale = fig.colorbar(overlay, ax=heatmap, fraction=.035, pad=.025)
    scale.set_label("Gain per cell ×1000", fontsize=8)
    scale.ax.tick_params(labelsize=8)
    whole.set_axis_off()
    heatmap.set_axis_off()

    boxes = [(220, 1000, 540, 1240), (900, 625, 1220, 865)]
    rows = zip(("Wood debris", "Mushroom cap"), ("#e8a33e", "#6ddaff"), boxes)
    for idx, (caption, color, (left, top, right, bottom)) in enumerate(rows, 1):
        whole.add_patch(Rectangle((left, top), right-left, bottom-top, fill=False, color=color, lw=1.6))
        for col, key in enumerate(("GT", "ODTSR", "Uniform", "Saved JPEG")):
            ax = fig.add_subplot(layout[idx, col])
            ax.imshow(images[key][top:bottom, left:right], interpolation="nearest")
            ax.set_title(f"{caption} · {key}", fontsize=10)
            ax.set_axis_off()
    fig.savefig(DEST / "attribution.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def main():
    row = next(row for row in manifest() if row["id"] == "0152" and row["split"] == "dev")
    case = read(DEST.parent / "example.json")
    prior = previous("0152")
    input_digests = {key: sha(ROOT / row[key]) for key in ("lr", "hr", "sr")}
    assert input_digests == prior["asset_sha256"]
    assert sha(rd.OUT / "best.pt") == read(rd.OUT / "validation_status.json")["best_sha256"]
    rd.init_worker()
    metric = rd.jpeg.METRIC.model
    _, gt, base, sr = assets(row)
    width, height = gt.size
    alpha = prior["rates"][0]["alpha_mean"]
    uniform = blend(base, sr, alpha)
    _, _, _, regional, _, _ = next(rd.regional_outputs(row, [RATE]))
    jpeg_path = DEST.parent / "example.jpg"
    payload = jpeg_path.read_bytes()
    assert payload == encode(regional, case["quality"])
    assert 8 * len(payload) / (width * height) == case["bpp"]
    with Image.open(jpeg_path) as jpeg_img:
        assert jpeg_img.size == gt.size and jpeg_img.format == "JPEG"
        sampling = JpegImagePlugin.get_sampling(jpeg_img)
    matched_baseline = next(entry for entry in read(rd.CNN_I_RD / "metrics.json") if
                            entry["id"] == "0152" and entry["target"] == RATE and entry["method"] == "ODTSR")
    qfs = {"Bicubic + JPEG": prior["rates"][0]["proxy_q"], "ODTSR + JPEG": matched_baseline["quality"],
           "Uniform + JPEG": prior["rates"][0]["candidates"][0]["quality"], "Uniform + JPEG QF33": 33}
    input_methods = {"Bicubic + JPEG": base, "ODTSR + JPEG": sr,
                     "Uniform + JPEG": uniform, "Uniform + JPEG QF33": uniform}
    buffers = {key: encode(image, qfs[key]) for key, image in input_methods.items()}
    buffers["Saved JPEG"] = payload
    qfs["Saved JPEG"] = case["quality"]
    images = {"GT": gt, "Bicubic": base, "ODTSR": sr, "Uniform": uniform, "Regional": regional}
    images.update({name: decoded(buf) for name, buf in buffers.items()})
    ref = rgb_array(gt)
    ref_tensor = as_tensor(ref)
    ref_features = [lpips.normalize_tensor(x) for x in metric.net(metric.scaling_layer(ref_tensor))]
    direct = lambda array: float(metric(as_tensor(array), ref_tensor).item())
    result, maps = {}, {}
    for name, img in images.items():
        arr = rgb_array(img)
        rgb_rmse = rmse(arr - ref)
        value = dict(lpips=direct(arr), rgb_rmse=rgb_rmse,
                     rgb_psnr=20 * float(np.log10(255 / rgb_rmse)) if rgb_rmse else None)
        if name in buffers:
            value.update(bpp=8 * len(buffers[name]) / (width * height), bytes=len(buffers[name]), qf=qfs[name])
        if name in ("ODTSR", "Uniform", "Regional", "Saved JPEG"):
            maps[name] = layer_maps(metric, as_tensor(arr), ref_features)
            value["lpips_layers"] = [float(m.mean(dtype=np.float64)) for m in maps[name]]
            assert abs(sum(value["lpips_layers"]) - value["lpips"]) < 2e-7
        result[name] = value
    assert result["GT"]["lpips"] == 0
    assert abs(result["Saved JPEG"]["lpips"] - case["jpeg_lpips_direct"]) < 2e-7
    assert abs(result["ODTSR"]["lpips"] - case["odtsr_uncompressed_lpips_direct"]) < 2e-7
    assert abs(result["Uniform + JPEG"]["lpips"] - prior["rates"][0]["candidates"][0]["lpips"]) < 2e-7

    raw, mixed = rgb_array(sr), rgb_array(uniform)
    freq = {}
    for sigma in (1.5, 3.0):
        low_raw, low_mix = gaussian(raw, sigma), gaussian(mixed, sigma)
        high_raw, high_mix = raw - low_raw, mixed - low_mix
        hi_swap, lo_swap = low_raw + high_mix, low_mix + high_raw
        high_luma_swap = raw + ((high_mix - high_raw) @ LUMA)[..., None]
        ref_high = ref - gaussian(ref, sigma)
        report = {"only_high_band_from_uniform": direct(np.clip(hi_swap, 0, 255)),
                  "only_high_luma_band_from_uniform": direct(np.clip(high_luma_swap, 0, 255)),
                  "only_low_band_from_uniform": direct(np.clip(lo_swap, 0, 255)),
                  "gaussian_blur_odtsr": direct(low_raw),
                  "clipped_pixel_fraction_high_swap": float(((hi_swap < 0) | (hi_swap > 255)).any(axis=2).mean()),
                  "clipped_pixel_fraction_low_swap": float(((lo_swap < 0) | (lo_swap > 255)).any(axis=2).mean())}
        report["luma_high_band"] = {name: {"rms": rmse(high @ LUMA), "rmse_vs_gt": rmse((high - ref_high) @ LUMA)}
                                   for name, high in (("ODTSR", high_raw), ("Uniform", high_mix), ("GT", ref_high))}
        freq[str(sigma)] = report

    def shift_check(inp):
        blurred = gaussian(inp @ LUMA, 1.5)
        yy, xx = np.mgrid[8:height-8, 8:width-8]
        return sorted((rmse(blurred[yy + dy, xx + dx] - gt_luma), dx, dy)
                      for dy in range(-2, 3) for dx in range(-2, 3))

    gt_luma = gaussian(ref @ LUMA, 1.5)[8:-8, 8:-8]
    shift = shift_check(raw)
    delta_luma = ((mixed - raw) @ LUMA)[..., None]
    color = {"only_luma_from_uniform": direct(np.clip(raw + delta_luma, 0, 255)),
             "only_chroma_from_uniform": direct(np.clip(mixed - delta_luma, 0, 255))}

    polygon = [(round(x / 467 * width), round(y / 310 * height)) for x, y in CAPS]
    locations = {}
    for name in ("Uniform", "Saved JPEG"):
        gains = [a - b for a, b in zip(maps["ODTSR"], maps[name])]
        grid, cap_gain, cap_area = spatial_breakdown(gains, metric, ref.shape[:2], polygon)
        layer_gain = [float(diff.mean(dtype=np.float64)) for diff in gains]
        assert abs(grid.sum() - sum(layer_gain)) < 2e-9
        locations[name] = dict(layer_gain=layer_gain, grid_gain=grid.tolist(), cap_area_fraction=cap_area,
                               cap_gain=cap_gain, outside_cap_gain=float(grid.sum() - cap_gain))
    save_json(DEST / "audit.json", dict(image_id=row["id"], input_sha256=input_digests, jpeg_sampling=sampling,
              jpeg_sha256=hashlib.sha256(payload).hexdigest(), alpha=alpha, direct_metrics=result,
              frequency_ablation=freq, color_ablation=color, feature_attribution=locations,
              raw_odtsr_best_luma_shift=dict(rmse=shift[0][0], dx=shift[0][1], dy=shift[0][2]),
              polygon_xy=polygon))
    save_plot({key: np.asarray(value) for key, value in images.items()}, polygon,
              np.asarray(locations["Saved JPEG"]["grid_gain"]), width, height)


if __name__ == "__main__":
    main()
