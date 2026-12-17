"""Validate real ODTSR tile skipping before the eight-source quality experiment."""

import argparse
import json
import os
import resource
from time import perf_counter

from common import ROOT, RUN, RATES, Curve, Image, encode, np, rgb, manifest, now, save_json, sha, torch
from step2_sparse import TILE, STRIDE, SparseInference, load_generator

OUT = ROOT / 'runs/step2_tile_v1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    frozen = json.loads((ROOT / 'configs/protocol.json').read_text())
    teacher = json.loads((ROOT / 'configs/teacher_diagnostic_v1.json').read_text())
    dev = [row for row in manifest() if row['split'] == 'dev']
    ids = teacher['search_ids']
    assert len(dev) == 80 and ids == [row['id'] for row in dev[:8]]
    assert frozen['manifest_sha256'] == sha(ROOT / 'configs/manifest.json')
    checkpoint = RUN / 'checkpoints/best.pt'
    assert sha(checkpoint) == teacher['protected_sha256']['runs/step1/checkpoints/best.pt']
    protocol = dict(
        dev_ids=ids, split={'train': 720, 'dev': 80}, reserved_test='sealed', bpp=RATES,
        ratios=[0., .25, .5, .75, 1.], tile_count='round(ratio * N), endpoints 0/N',
        baseline=['original ODTSR', 'bicubic', 'full ODTSR + predicted scalar alpha'],
        alpha='frozen RGB+bpp CNN, mean of the smoothed full alpha map',
        jpeg=frozen['jpeg'], online_q='exhaustive integer Q 1..100, nearest actual bpp, ties lower Q',
        comparison='interpolated full-image LPIPS Alex v0.1 on common brackets, actual JPEG separately',
        cpu_offload='same layerwise implementation as Step1, vram limit 0; BF16',
        tile_latent=TILE, stride_latent=STRIDE, seed=42, cfg=1., fidelity=1., prompt='',
        border='original latent weights, base VAE condition fallback, 16px inward fade after wavelet',
        balance='same global alpha across full and sparse for each source/rate',
        timing='warmup then three paired repeats; decoded LR through JPEG, evaluation excluded',
        search='greedy one tile at a time from full; render, encode and score every candidate',
        random_seeds=[20261109, 20261110, 20261111],
        smoke_endpoint='exact RGB full and empty; finite partial, exact uncovered RGB, actual calls = K',
        controller_sha256=sha(checkpoint), sr_checkpoint_sha256=frozen['generator_checkpoint_sha256'],
        manifest_sha256=frozen['manifest_sha256'],
    )
    path = OUT / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise RuntimeError(f'Frozen protocol differs from {path}')
    else:
        save_json(path, protocol)
    if args.prepare_only:
        print(path, flush=True)
        return

    torch.set_num_threads(4)
    torch.empty(1, device='cuda')
    start = perf_counter()
    model = load_generator()
    print(f'Model loaded in {perf_counter() - start:.2f}s on physical GPU {os.getenv("STEP2_GPU_INDEX")}', flush=True)
    row = dev[0]
    lr = rgb(ROOT / row['lr'])
    bicubic = lr.resize((lr.width * 4, lr.height * 4), Image.Resampling.BICUBIC)
    sparse = SparseInference(model, bicubic)
    full_indices = tuple(range(len(sparse.tiles)))
    partial = (len(full_indices) // 2,)

    with torch.inference_mode():
        original = sparse.original()
        output, calls = sparse.run(full_indices, {})
        difference = np.abs(np.asarray(original, dtype=np.int16) - np.asarray(output, dtype=np.int16))
        print(f'Full endpoint {calls} calls, max pixel difference={difference.max()}', flush=True)
        assert calls == len(full_indices) and difference.max() == 0
        output, calls = sparse.run((), {})
        assert calls == 0 and np.array_equal(output, bicubic)
        state = sparse.prepare({})
        predictions = sparse.predict(state, full_indices, {})
        replay = sparse.render(state, predictions, partial, {})
        direct, calls = sparse.run(partial, {})
        assert calls == len(partial) and direct.size == bicubic.size
        assert np.array_equal(replay, direct), 'Cached replay and actual sparse forward differ'
        y, x = sparse.tiles[partial[0]]
        uncovered = np.ones((bicubic.height, bicubic.width), dtype=bool)
        uncovered[y:y + TILE * 8, x:x + TILE * 8] = False
        assert uncovered.any() and np.array_equal(np.asarray(direct)[uncovered], np.asarray(bicubic)[uncovered])
        original.save(OUT / 'smoke_full.png')
        direct.save(OUT / 'smoke_partial.png')
        Image.fromarray(np.uint8(~uncovered) * 255).save(OUT / 'smoke_coverage.png')
        del state, predictions

    records = []
    for repeat in range(3):
        methods = [('full', full_indices), ('partial', partial), ('bicubic', ())]
        if repeat % 2:
            methods.reverse()
        for name, indices in methods:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            lr = rgb(ROOT / row['lr'])
            request = SparseInference(model, lr.resize(bicubic.size, Image.Resampling.BICUBIC))
            times = {}
            output, calls = request.run(indices, times)
            sr_seconds = perf_counter() - start
            curve = Curve(output)
            q = curve.nearest(RATES[0])
            payload = encode(output, q)
            end = perf_counter()
            record = dict(source=row['id'], method=name, repeat=repeat + 1, calls=calls, total_tiles=len(full_indices),
                          sr_seconds=sr_seconds, jpeg_seconds=end-start-sr_seconds, e2e_seconds=end-start,
                          steps_seconds=times, q=q, bpp=8*len(payload)/(output.width*output.height),
                          peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved(),
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            records.append(record)
            print(json.dumps(record), flush=True)
            save_json(OUT / 'smoke_timing.json', records)
    save_json(OUT / 'smoke_passed.json', dict(time=now(), source=row['id'], full_exact=True,
                                             empty_exact=True, uncovered_exact=True, cache_replay_exact=True,
                                             physical_gpu=os.getenv('STEP2_GPU_INDEX')))


if __name__ == '__main__':
    main()
