import argparse
import random
import time
from common import *
from evaluate import Evaluator


def checkpoint(path, model, optimizer, scheduler, epoch, best):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), epoch=epoch, best=best,
                    protocol_sha256=sha(ROOT/'configs/protocol.json')), tmp)
    tmp.replace(path)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261106)
    np.random.seed(20261106)
    random.seed(20261106)
    torch.backends.cudnn.benchmark = False
    rows = manifest()
    assert (RUN/'labels_complete.json').exists(), 'Full frozen dataset required before training'
    train_rows = [r for r in rows if r['split']=='train']
    dev_rows = [r for r in rows if r['split']=='dev']
    assert len(train_rows)==720 and len(dev_rows)==80
    cache = {}
    samples = []
    for row in train_rows:
        with np.load(RUN/f"labels/{row['id']}.npz") as z:
            cache[row['id']] = dict(lr=tensor(rgb(ROOT/row['lr'])),
                                    costs=torch.from_numpy(z['costs']), areas=torch.from_numpy(z['areas']))
            samples += [(row['id'], ri) for ri in range(2) if z['valid'][ri]]
    if len(samples)<720:
        raise RuntimeError(f'Too few source-rate labels: {len(samples)}; inspect rate feasibility')
    save_json(RUN/'training_data_audit.json', dict(samples=len(samples),
              train_sources_used=len({x[0] for x in samples}),train_sources=720,dev_sources=80))
    model = Controller().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    start, best = 0, float('inf')
    latest = RUN/'checkpoints/latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        assert state['protocol_sha256']==sha(ROOT/'configs/protocol.json')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler']); start=state['epoch']; best=state['best']
    evaluator = Evaluator()
    for epoch in range(start+1, 31):
        model.train()
        order = samples.copy()
        random.Random(20261106+epoch).shuffle(order)
        total = 0.
        updates = 0
        for base in range(0, len(order), 8):
            group = order[base:base+8]
            opt.zero_grad(set_to_none=True)
            for ident, ri in group:
                data = cache[ident]
                logits, alpha = model(data['lr'][None].cuda(), RATES[ri])
                loss = objective(logits, alpha, data['costs'][ri][None].cuda(), data['areas'][None].cuda())
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                (loss/len(group)).backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step(); updates += 1
            if updates==1 or updates%20==0:
                progress = dict(time=now(),epoch=epoch,total_epochs=30,updates=updates,
                                samples_seen=min(base+8,len(order)),samples_per_epoch=len(order),
                                mean_loss=total/min(base+8,len(order)))
                save_json(RUN/'train_progress.json', progress)
                print('TRAIN_UPDATE', json.dumps(progress), flush=True)
        sched.step()
        if epoch%10==0:
            summary = evaluator.run(model, dev_rows, RUN/f'dev/epoch_{epoch:03d}')
            score = summary['selection_score']
            if score<best:
                best=score
                checkpoint(RUN/'checkpoints/best.pt',model,opt,sched,epoch,best)
        checkpoint(latest,model,opt,sched,epoch,best)
        with (RUN/'history.jsonl').open('a') as f:
            f.write(json.dumps(dict(epoch=epoch,loss=total/len(order),best=best if math.isfinite(best) else None))+'\n')
    best_state=torch.load(RUN/'checkpoints/best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best_state['model'])
    summary=evaluator.run(model,dev_rows,RUN/'dev/best',save_images=True)
    save_json(RUN/'training_complete.json',dict(time=now(),best_epoch=best_state['epoch'],summary=summary))


if __name__=='__main__':
    main()
