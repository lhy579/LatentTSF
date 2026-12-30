"""Compare exact candidate scores by batched rerun and cached latent update on CPU."""
import argparse
import json
from statistics import median
from time import perf_counter_ns

import torch

from .evaluate import inject, OUT
from .train import CACHE, VALID, L, TEST, load_hourly, windows, build
from .repair import candidates, response


@torch.inference_mode()
def benchmark(name, cache, repeats):
    ae, model = build(name,42)
    model.load_state_dict(torch.load(cache/f"{name}_latent_42.pt",weights_only=True,map_location="cpu"))
    model.eval()
    w = response(model)
    x = windows(load_hourly(name), VALID, TEST)[0:1,:L]
    dirty, _ = inject(x,12,8.,torch.Generator().manual_seed(2026))
    b,t,c,value = candidates(dirty,3.)
    rows = torch.arange(len(t))
    z = ae.encode(dirty)
    future = model.forecast(z)
    base = ae.decode(future)

    def rerun():
        batch = dirty.repeat(len(b),1,1)
        batch[rows,t,c] = value
        pred = ae.decode(model.forecast(ae.encode(batch)))
        return (pred - base).square().mean((1,2))

    def update():
        changed = dirty[b,t].clone()
        changed[rows,c] = value
        dz = ae.encode(changed) - z[b,t]
        pred = ae.decode(future + w.T[t,:,None]*dz[:,None,:])
        return (pred - base).square().mean((1,2))

    reference, fast = rerun(), update()
    torch.testing.assert_close(fast,reference,rtol=1e-4,atol=1e-7)
    assert torch.equal(reference.topk(4).indices,fast.topk(4).indices)
    times = {"rerun":[], "update":[]}
    for i in range(10+repeats):
        for fn in ((rerun,update) if i%2==0 else (update,rerun)):
            start=perf_counter_ns()
            fn()
            elapsed=(perf_counter_ns()-start)/1e6
            if i>=10:
                times[fn.__name__].append(elapsed)
    return dict(dataset=name,seed=42,candidates=len(b),repetitions=repeats,
                rerun_ms=median(times["rerun"]),update_ms=median(times["update"]),
                max_abs_diff=(reference-fast).abs().max().item(),
                top4_equal=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=type(CACHE),default=CACHE)
    p.add_argument("--out",type=type(OUT),default=OUT)
    p.add_argument("--repeats",type=int,default=100)
    a=p.parse_args()
    torch.set_num_threads(1)
    data=[benchmark(name,a.cache,a.repeats) for name in ("ETTh1","ETTh2")]
    a.out.mkdir(parents=True,exist_ok=True)
    s=json.dumps(data,indent=2)
    (a.out/"benchmark.json").write_text(s+"\n",encoding="utf-8")
    print(s)
