"""Meaningful preflight: endpoint fidelity, rate bracket, LR-only gradients and actual teacher path."""
import tempfile
import lpips
from common import *
from labels import Labeler
from evaluate import Evaluator


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    b=Image.fromarray(rng.integers(0,256,(260,516,3),dtype=np.uint8))
    s=Image.fromarray(rng.integers(0,256,(260,516,3),dtype=np.uint8))
    assert np.array_equal(np.asarray(blend(b,s,0)),np.asarray(b))
    assert np.array_equal(np.asarray(blend(b,s,1)),np.asarray(s))
    for alpha in ALPHAS:
        full=alpha_map(np.full((2,3),alpha,np.float32),516,260)
        assert np.allclose(full,alpha)
    c=Curve(b)
    for rate in RATES:
        bracket=c.bracket(rate)
        if bracket:
            lo,hi,weight=bracket
            assert abs((1-weight)*c.rates[lo]+weight*c.rates[hi]-rate)<1e-7
    # Actual round1 source only for engineering smoke, outside all production manifests/caches.
    old_manifest=list(__import__('csv').DictReader((OLD/'configs/manifest.csv').open()))
    source=old_manifest[0]
    row=dict(id='smoke_'+source['image_id'],split='smoke',
             lr=str(OLD/source['lr_path']),hr=str(OLD/source['hr_path']),
             sr=str(OLD/f"runs/main/sr/png/{source['image_id']}x4.png"))
    dest=RUN/'smoke/label.npz'
    labeler=Labeler()
    labeler.one(row,dest)
    del labeler
    torch.cuda.empty_cache()
    model=Controller().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    lr=tensor(rgb(row['lr']))[None].cuda()
    with np.load(dest) as z:
        ri=int(np.flatnonzero(z['valid'])[0])
        cost=torch.from_numpy(z['costs'][ri])[None].cuda()
        area=torch.from_numpy(z['areas'])[None].cuda()
    losses=[]
    before={k:v.detach().clone() for k,v in model.named_parameters()}
    for i in range(8):
        opt.zero_grad()
        logits,alpha=model(lr,RATES[ri])
        assert alpha.shape==cost.shape[:1]+cost.shape[2:]
        loss=objective(logits,alpha,cost,area)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step();losses.append(float(loss.detach()))
    assert losses[-1]<losses[0], losses
    assert any(not torch.equal(before[k],v) for k,v in model.named_parameters())
    assert alpha.min()>=0 and alpha.max()<=1
    torch.save(dict(model=model.state_dict()),RUN/'smoke/controller.pt')
    restored=Controller().cuda().eval()
    restored.load_state_dict(torch.load(RUN/'smoke/controller.pt',map_location='cpu',weights_only=False)['model'])
    with torch.no_grad():
        assert torch.equal(restored(lr,RATES[ri])[1],model.eval()(lr,RATES[ri])[1])
        for height,width in [(65,129),(128,192),(129,193)]:
            _,small=restored(torch.zeros(1,3,height,width,device='cuda'),RATES[0])
            assert small.shape==(1,math.ceil(height/64),math.ceil(width/64))
    summary=Evaluator().run(model,[row],RUN/'smoke/evaluation',save_images=True)
    # Smoke baseline cache cannot coincide with production IDs.
    save_json(RUN/'smoke/checks.json',dict(time=now(),passed=True,losses=losses,
              parameters=sum(p.numel() for p in model.parameters()),summary=summary,
              disclaimer='Engineering smoke only. Weights discarded; no production training or evaluation evidence.'))
    print('PREFLIGHT PASS',losses,flush=True)


if __name__=='__main__':
    main()
