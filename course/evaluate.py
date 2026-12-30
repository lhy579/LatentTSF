"""Paired robustness experiments. Labels and injected positions are for scoring only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import torch

from .train import CACHE, ROOT, L, H, WIDTH, VALID, TEST, build, load_hourly, windows
from .repair import response, forecasts

OUT = ROOT / "course_output"
SCENARIOS = {"original": (0, 0.), "weak": (12, 4.), "strong": (12, 8.),
             "mixed": (12, "4/8/12")}



def inject(history, count, amplitude, generator):
    """Choose different hours separated by >=3 steps, one channel per hour.

    One random hour in each of count disjoint strata, two-hour left margin.
    Paired across methods, strengths and training seeds. No change to targets.
    """
    corrupt, mask = history.clone(), torch.zeros_like(history, dtype=torch.bool)
    if count:
        n, length, channels = history.shape
        width = length // count
        if width < 5:
            raise ValueError("Not enough separation")
        shape = (n, count)
        t = torch.arange(count) * width + torch.randint(2, width-1, shape, generator=generator)
        c = torch.randint(channels, shape, generator=generator)
        row = torch.arange(n)[:, None]
        signs = 2*torch.randint(2, shape, generator=generator)-1
        if amplitude == "4/8/12":
            # Exploratory test: four of each severity, permuted within each window.
            amplitudes = torch.tensor([4.,8.,12.]).repeat(count//3)
            order = torch.rand(shape, generator=generator).argsort(dim=1)
            amplitude = amplitudes[order]
        perturb = signs * amplitude
        corrupt[row, t, c] += perturb
        mask[row, t, c] = True
    return corrupt, mask


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run(name, seed, cache, out, budget, n, noise_seed):
    ae, model = build(name, seed)
    file = cache / f"{name}_latent_{seed}.pt"
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    model.eval()
    w = response(model)
    history = windows(load_hourly(name), VALID, TEST)[:n]
    rows = []
    for scenario, (k, strength) in SCENARIOS.items():
        gen = torch.Generator().manual_seed(noise_seed)
        sums = defaultdict(lambda: defaultdict(float))
        paired = []
        for j, batch in enumerate(history.split(32)):
            x, y = batch[:, :L], batch[:, L:]
            dirty, mask = inject(x, k, strength, gen)
            baseline = ae.decode(model(ae.encode(x), None, None, None))
            pred, (b,t,c,value), scores, picks = forecasts(dirty, ae, model, w, budget)
            if j == 0 and scenario == "strong":
                example = []
                for i in (b == 0).nonzero().flatten().tolist():
                    ti, ci = t[i].item(), c[i].item()
                    example.append(dict(hour=ti, channel=ci, measured=dirty[0,ti,ci].item(),
                                        replacement=value[i].item(), injected=mask[0,ti,ci].item(),
                                        amplitude=scores["amplitude"][i].item(),
                                        effect=scores["impact"][i].item(),
                                        by_amplitude=picks["amplitude"][i].item(),
                                        by_impact=picks["impact"][i].item()))
                if example:
                    table(out/f"example_{name}_{seed}.csv", example)
            err = {}
            drift = {}
            for method in pred:
                a = sums[method]
                pick = picks[method]
                e = pred[method] - y
                d = pred[method] - baseline
                err[method] = e.square().mean((1, 2))
                drift[method] = d.square().mean((1, 2))
                a["mse"] += err[method].double().sum().item()
                a["mae"] += e.abs().mean((1, 2)).double().sum().item()
                a["drift"] += drift[method].double().sum().item()
                a["edits"] += pick.sum().item()
                a["hits"] += mask[b[pick], t[pick], c[pick]].sum().item()
            for i in range(len(batch)):
                paired.append([j*32+i,err["impact"][i].item()-err["amplitude"][i].item(),
                               drift["impact"][i].item()-drift["amplitude"][i].item()])
        for method in sums:
            a = sums[method]
            row = dict(dataset=name, seed=seed, noise_seed=noise_seed, scenario=scenario,
                       spikes=k, sigma=strength, budget=budget, method=method, n=len(history))
            row.update({key: a[key] / len(history) for key in ("mse","mae","drift","edits","hits")})
            rows.append(row)
        if scenario != "original":
            with (out/f"paired_{name}_{seed}_{scenario}.csv").open("w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(("window","delta_mse_impact_minus_amplitude","delta_drift_impact_minus_amplitude"))
                wr.writerows(paired)
        a, d = sums["amplitude"], sums["impact"]
        print(f"{name} {seed} {scenario:8} n={len(history)}  amplitude/impact MSE "
              f"{a['mse']/len(history):.6f}/{d['mse']/len(history):.6f}  "
              f"drift {a['drift']/len(history):.8f}/{d['drift']/len(history):.8f}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", choices=WIDTH, default=list(WIDTH))
    p.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--budget", type=int, default=4)
    p.add_argument("--noise-seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=TEST-VALID-H+1)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.limit < 1:
        p.error("limit must be positive")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, training = [], []
    for seed in args.seeds:
        for name in args.data:
            for mode in ("raw", "latent"):
                path = args.cache / f"{name}_{mode}_{seed}.json"
                if path.is_file():
                    rec = json.loads(path.read_text(encoding="utf-8"))
                    rec["epochs"] = len(rec.pop("history"))
                    training.append(rec)
            rows.extend(run(name, seed, args.cache, args.out, args.budget, args.limit, args.noise_seed))
    if training:
        table(args.out/"baselines.csv",training)
    table(args.out/"robustness.csv",rows)
    print("Saved baselines.csv and robustness.csv", flush=True)


if __name__ == "__main__":
    main()
