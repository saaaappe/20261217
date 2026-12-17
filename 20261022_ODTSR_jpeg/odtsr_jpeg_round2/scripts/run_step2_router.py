"""Run the frozen Step2 timing replication, sample expansion and router pilot."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
from time import perf_counter

from common import ROOT, RUN, RATES, Controller, manifest, now, save_json, sha, torch
from run_step2_search import gpu_peers, measure
from step2_sparse import load_generator

OUT = ROOT / 'runs/step2_router_v1'
PILOT = ROOT / 'runs/step2_tile_v1'
SEED = 20261130
RATIOS = [.75, .5]
RETEST_METHODS = [('predicted_uniform', 1.)] + [
    (method, ratio) for ratio in RATIOS for method in ('alpha', 'hr_search')]


class GPUOccupied(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def set_status(phase, **details):
    save_json(OUT / 'status.json', dict(time=now(), phase=phase, pid=os.getpid(),
                                        gpu=os.getenv('STEP2_GPU_INDEX'), **details))
    print(phase, details, flush=True)


def freeze():
    rows = manifest()
    pilot = read(PILOT / 'protocol.json')
    assert (PILOT / 'complete.json').exists()
    manifest_digest = sha(ROOT / 'configs/manifest.json')
    controller_digest = sha(RUN / 'checkpoints/best.pt')
    assert manifest_digest == pilot['manifest_sha256']
    assert controller_digest == pilot['controller_sha256']
    # Draw by source ID with a fixed seed, independently of model output or target quality.
    dev_candidates = sorted(row['id'] for row in rows if row['split'] == 'dev'
                            and row['id'] not in pilot['dev_ids'])
    train_candidates = sorted(row['id'] for row in rows if row['split'] == 'train')
    dev = random.Random(SEED).sample(dev_candidates, 16)
    train = random.Random(SEED + 1).sample(train_candidates, 32)
    assert len(set(dev + train + pilot['dev_ids'])) == 56
    fixed = dict(
        seed=SEED, original_dev_ids=pilot['dev_ids'], additional_dev_ids=dev, train_ids=train,
        selection='Uniform source ID sampling without replacement from remaining dev and train, respectively',
        rates=RATES, primary_bpp=RATES[0], primary_ratio=.75, challenge_ratio=.5, ratios=RATIOS,
        holdout='Sealed. Additional dev fixed before new outcomes and plays no part in training or tuning.',
        remeasure='Pilot full + alpha, alpha rank and HR rank, both ratios and rates; retain complete clean pairs, rerun all selected methods for incomplete source-rate groups',
        additional_dev_methods=['predicted_uniform', 'alpha', 'gradient', 'random', 'hr_search'],
        router_methods=['lr_router', 'lr_bpp_router', 'alpha'],
        router_training=dict(epochs=25, seed=SEED+2, lr=.0003, weight_decay=.0001,
                             loss='mean pairwise logistic over retained and deleted teacher tiles',
                             rate_input='Same architecture. Zero condition for LR; target log-bpp for LR+bpp.',
                             resolution='LR at native scale; pooled convolution features aligned to valid tile footprint',
                             checkpoint='Final epoch, fixed ahead of time. No dev tuning.',
                             inputs='LR and compute ratio for both routers. No shared alpha, SR or HR enters router.'),
        labels='Real tiled SR predictions, latent fallback and full-image JPEG, cached replay after pilot parity. Greedy delete to K; choose by interpolated standard LPIPS, mask lexicographic ties.',
        accounting=dict(repeats=3, clean='No peer compute processes before, during or after timed request',
                        strict_actual_jpeg='Each bpp and pair difference within 2% of target',
                        exploratory_margins=dict(latency_saving_pct=20, mean_delta_lpips=.005)),
        jpeg=pilot['jpeg'], random_seeds=pilot['random_seeds'],
        controller_sha256=controller_digest, manifest_sha256=manifest_digest,
        original_protocol_sha256=sha(PILOT / 'protocol.json'),
        sr_checkpoint_sha256=pilot['sr_checkpoint_sha256'],
    )
    for row in rows:
        if row['id'] in set(dev + train + pilot['dev_ids']):
            for key in ('lr', 'hr'):
                if not (ROOT / row[key]).is_file():
                    raise RuntimeError(f'Missing planned {key} for {row["id"]}')
    path = OUT / 'protocol.json'
    if path.exists() and read(path) != fixed:
        raise RuntimeError(f'Frozen protocol differs from {path}')
    if not path.exists():
        save_json(path, fixed)
    return fixed


def clean_measure(callback):
    from threading import Event, Thread

    if gpu_peers():
        raise GPUOccupied('Peer GPU process present at trial start.')
    stop = Event()
    contention = []

    def watch():
        while not stop.wait(2):
            try:
                peers = gpu_peers()
            except Exception as error:
                contention.append(f'GPU query failed: {error}')
                return
            if peers:
                contention.extend(peers)
                return

    thread = Thread(target=watch, daemon=True)
    thread.start()
    try:
        record = callback()
    finally:
        stop.set()
        thread.join()
    if contention or record['concurrent_gpu_pids'] or gpu_peers():
        save_json(OUT / 'last_rejected_timing.json', dict(time=now(), trial=record, contention=contention))
        raise GPUOccupied('Another GPU process was detected during timing; discarded that trial.')
    return record


def retime(model, controller, rows, protocol):
    for source in protocol['original_dev_ids']:
        for rate in protocol['rates']:
            old = PILOT / 'sources' / source / f'{rate:.4f}'
            target = OUT / 'retime' / source / f'{rate:.4f}' / 'timings.json'
            prior = [record for record in read(old / 'timings.json')
                     if (record['method'], record['ratio']) in RETEST_METHODS]
            assert len(prior) == len(RETEST_METHODS) * 3
            saved = read(target) if target.exists() else []
            if len(saved) == len(prior):
                continue
            if not any(r['timing']['concurrent_gpu_pids'] for r in prior):
                save_json(target, [dict(r, provenance='pilot_clean_boundaries') for r in prior])
                continue
            set_status('retime_pilot', source=source, rate=rate, complete=len(saved), total=len(prior))
            done = {(r['repeat'], r['method'], r['ratio']) for r in saved}
            for repeat in range(1, 4):
                choices = [r for r in prior if r['repeat'] == repeat]
                random.Random(SEED + repeat).shuffle(choices)
                for r in choices:
                    if (repeat, r['method'], r['ratio']) in done:
                        continue
                    timing = clean_measure(lambda: measure(model, controller, rows[source], rate,
                                                            r['method'], tuple(r['mask'])))
                    if timing['dit_calls'] != r['tiles_run'] or timing['q'] != r['q'] or timing['bpp'] != r['bpp']:
                        raise RuntimeError(f'Pilot replay differs for {source} {rate} {r["method"]}')
                    saved.append(dict(r, timing=timing, provenance='new_clean_remeasurement'))
                    save_json(target, saved)
    save_json(OUT / 'retime/complete.json', dict(time=now(), pairs=16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    protocol = freeze()
    if args.freeze_only:
        print(OUT / 'protocol.json')
        return
    with (OUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if (OUT / 'complete.json').exists():
                return
            if gpu_peers():
                raise GPUOccupied('Selected GPU is already shared.')
            torch.set_num_threads(4)
            torch.empty(1, device='cuda')
            set_status('model_loading')
            start = perf_counter()
            model = load_generator()
            print(f'Model loaded in {perf_counter()-start:.2f}s', flush=True)
            controller = Controller().cuda().eval()
            controller.load_state_dict(torch.load(RUN / 'checkpoints/best.pt', map_location='cpu',
                                                  weights_only=False)['model'])
            rows = {row['id']: row for row in manifest()}
            with torch.inference_mode():
                if not (OUT / 'retime/complete.json').exists():
                    # Warm up the original/sparse stack before the first timed request.
                    from common import Image, rgb
                    from step2_sparse import SparseInference

                    lr = rgb(ROOT / rows[protocol['original_dev_ids'][0]]['lr'])
                    b = lr.resize((lr.width*4, lr.height*4), Image.Resampling.BICUBIC)
                    warmup = SparseInference(model, b)
                    warmup.run(tuple(range(len(warmup.tiles))), {})
                    retime(model, controller, rows, protocol)
            from step2_router_study import study

            study(model, controller, rows, protocol)
        except GPUOccupied as error:
            set_status('waiting_for_idle_gpu', reason=str(error))
            raise SystemExit(75) from None
        except Exception as error:
            set_status('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
