"""Full image JPEG validation, separate from spatial teacher supervision."""
import argparse
import csv
import lpips
from common import *


class Evaluator:
    def __init__(self):
        self.metric = lpips.LPIPS(net='alex', version='0.1', spatial=False).eval().cuda()
        self.metric.requires_grad_(False)

    @torch.inference_mode()
    def curve_scores(self, im, gt, rate):
        curve = Curve(im)
        gt_t = tensor(gt)[None].cuda()*2-1
        scores = {}
        def score(q):
            if q not in scores:
                scores[q] = self.metric(tensor(curve.decoded(q))[None].cuda()*2-1, gt_t).item()
            return scores[q]
        q = curve.nearest(rate)
        measured = score(q)
        bracket = curve.bracket(rate)
        interpolated = None
        if bracket:
            lo, hi, weight = bracket
            interpolated = (1-weight)*score(lo) + weight*score(hi)
        return dict(lpips=measured, bpp=curve.rates[q], quality=q,
                    relative_error=abs(curve.rates[q]-rate)/rate,
                    interp_lpips=interpolated, bracket=bracket)

    @torch.inference_mode()
    def run(self, model, rows, out, save_images=False):
        model.eval()
        results = []
        for row in rows:
            lr, gt, b, sr = assets(row)
            for ri, rate in enumerate(RATES):
                _, alpha = model(tensor(lr)[None].cuda(), rate)
                grid = alpha[0].cpu().numpy()
                spatial = alpha_map(grid, gt.width, gt.height)
                images = dict(controller=blend(b, sr, spatial),
                              predicted_uniform=blend(b, sr, float(spatial.mean())),
                              fixed=blend(b, sr, [.5, .75][ri]), B=b, S=sr)
                entries = []
                for method, im in images.items():
                    cache = RUN/f"dev_baselines/{row['id']}_{ri}_{method}.json"
                    if method in ('fixed', 'B', 'S') and cache.exists():
                        score = json.loads(cache.read_text())
                    else:
                        score = self.curve_scores(im, gt, rate)
                        if method in ('fixed', 'B', 'S'):
                            save_json(cache, score)
                    entries.append(dict(id=row['id'], target=rate, method=method, **score))
                anchor = next(x for x in entries if x['method']=='B')
                for entry in entries:
                    entry['strict_vs_B'] = (entry['relative_error'] <= .02 and anchor['relative_error'] <= .02
                                            and abs(entry['bpp']-anchor['bpp'])/rate <= .02)
                results.extend(entries)
                if save_images:
                    folder = Path(out)/'images'/row['id']/str(rate)
                    folder.mkdir(parents=True, exist_ok=True)
                    np.save(folder/'alpha_grid.npy', grid)
                    Image.fromarray(np.rint(spatial*255).astype(np.uint8)).save(folder/'alpha.png')
                    images['controller'].save(folder/'blend.png')
                    q = entries[0]['quality']
                    (folder/'controller.jpg').write_bytes(encode(images['controller'], q))
            print(f"DEV_COMPLETE {row['id']}", flush=True)
        metrics = []
        by_rate = []
        for rate in RATES:
            subset = [r for r in results if r['target']==rate]
            primary = [r for r in subset if r['method']=='controller']
            by_rate.append(float(np.mean([r['interp_lpips'] if r['interp_lpips'] is not None else 1. for r in primary])))
            for method in ('B','S','fixed','predicted_uniform'):
                other = {r['id']:r for r in subset if r['method']==method}
                pairs = [(r, other[r['id']]) for r in primary]
                feasible = [(a,b) for a,b in pairs if a['interp_lpips'] is not None and b['interp_lpips'] is not None]
                gains = [b['interp_lpips']-a['interp_lpips'] for a,b in feasible]
                strict = [(a,b) for a,b in pairs if a['relative_error']<=.02 and b['relative_error']<=.02
                          and abs(a['bpp']-b['bpp'])/rate <= .02]
                metrics.append(dict(target=rate, baseline=method, n_interpolated=len(gains),
                                    mean_interpolated_gain=float(np.mean(gains)) if gains else None,
                                    n_strict=len(strict),
                                    mean_measured_gain=float(np.mean([b['lpips']-a['lpips'] for a,b in strict])) if strict else None))
        summary = dict(selection_score=float(np.mean(by_rate)), comparisons=metrics,
                       missing_controller_brackets=sum(r['method']=='controller' and r['interp_lpips'] is None for r in results))
        save_json(Path(out)/'metrics.json', results)
        save_json(Path(out)/'summary.json', summary)
        return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    model = Controller().cuda()
    model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False)['model'])
    Evaluator().run(model, [r for r in manifest() if r['split']=='dev'], a.out, save_images=True)
