"""Supervise two SR producers and a labels -> train consumer. Fail closed."""
import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from common import *


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,4,3')
    args = parser.parse_args()
    gpus = args.gpus.split(',')
    assert len(gpus)==3 and len(set(gpus))==3
    RUN.mkdir(parents=True,exist_ok=True)
    lock = (RUN/'pipeline.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=json.loads((ROOT/'configs/protocol.json').read_text())
    assert protocol['manifest_sha256']==sha(ROOT/'configs/manifest.json')
    integrity_path=ROOT/'configs/code_sha256.json'
    if integrity_path.exists():
        for path, expected in json.loads(integrity_path.read_text()).items():
            assert sha(ROOT/path)==expected, f'Frozen code changed: {path}'
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    gpu_state={parts[0]:parts for line in query.strip().splitlines() if (parts := [p.strip() for p in line.split(',')])}
    for gpu in gpus:
        assert int(gpu_state[gpu][2])<100 and int(gpu_state[gpu][3])==0, f'GPU {gpu} is no longer idle; not launching'
    save_json(RUN/'launch.json',dict(time=now(),pid=os.getpid(),gpus=gpus,query=query,
              protocol_sha256=sha(ROOT/'configs/protocol.json')))
    children=[]
    logs=[]
    def spawn(name, command, gpu):
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu_state[gpu][1],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
                   MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',qwen_path=str(OLD/'models/Qwen-Image'))
        log=(RUN/f'logs/{name}.log').open('a',buffering=1)
        logs.append(log)
        child=subprocess.Popen([sys.executable,'-u',*command],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((name,child))
        print(f'START {name} PID={child.pid} GPU={gpu}',flush=True)
        return child
    try:
        def stop_requested(signum, frame):
            raise SystemExit(f'Stop requested by signal {signum}')
        signal.signal(signal.SIGTERM, stop_requested)
        producers=[]
        rows=manifest()
        for shard in range(2):
            shard_rows=[r for i,r in enumerate(rows) if i%2==shard]
            if all((ROOT/r['sr']).exists() for r in shard_rows):
                continue
            producers.append(spawn(f'sr_shard{shard}',[
                'scripts/generate_sr.py','--input_path',f'data/sr_shard{shard}',
                '--output_path',str(RUN/'sr'),'--trained_ckpt',str(OLD/'models/ODTSR/weight.pth'),
                '--scale','4','--cfg','1','--align_method','wavelet','--prompt','',
                '--device','cuda','--vram_management','--vram_limit','0','--skip_existing'],gpus[shard]))
        labeler=None
        trainer=None
        if not (RUN/'labels_complete.json').exists():
            labeler=spawn('labels',['scripts/labels.py'],gpus[2])
        while True:
            for name,p in children:
                code=p.poll()
                if code is not None and code!=0:
                    raise RuntimeError(f'{name} exited with {code}; see logs/{name}.log')
            if all(p.poll()==0 for p in producers):
                if not (RUN/'sr_complete.json').exists():
                    assert all((ROOT/r['sr']).exists() for r in rows)
                    save_json(RUN/'sr_complete.json',dict(time=now(),sources=len(rows)))
            if trainer is None and (RUN/'labels_complete.json').exists() and (labeler is None or labeler.poll()==0):
                trainer=spawn('train',['scripts/train.py'],gpus[2])
            stage='training' if trainer is not None else 'sr_and_supervision'
            save_json(RUN/'status.json',dict(time=now(),stage=stage,
                      sr_complete=len(list((RUN/'sr').glob('*.png'))),
                      labels_complete=len(list((RUN/'labels').glob('*.npz'))),
                      processes={n:dict(pid=p.pid,exit_code=p.poll()) for n,p in children}))
            if trainer is not None and trainer.poll()==0:
                assert (RUN/'training_complete.json').exists()
                save_json(RUN/'status.json',dict(time=now(),stage='complete'))
                break
            time.sleep(15)
    except BaseException as exc:
        save_json(RUN/'status.json',dict(time=now(),stage='failed',error=str(exc)))
        for name,p in children:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
        for name,p in children:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
        raise
    finally:
        for log in logs:
            log.close()


if __name__=='__main__':
    main()
