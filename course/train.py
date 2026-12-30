"""CPU reproduction of the hourly ETT recipe. Run from the repository root."""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch
from torch.nn import functional as F

from models.DLinear import Model
from my_AE import AutoEncoder
from my_train import compute_latent_loss

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/ETT-small"
CACHE = ROOT / "course_cache"
L, H, CHANNELS = 720, 96, 7
TRAIN, VALID, TEST = 8640, 11520, 14400
WIDTH = {"ETTh1": 32, "ETTh2": 64}
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/"
BATCH = 256


def load_hourly(name):
    """Match Dataset_ETT_hour. Only the first 12*30 days fit the scaler."""
    path = DATA / (name + ".csv")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL + path.name, timeout=60) as response:
            body = response.read()
        if not body.startswith(b"date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT") or body.count(b"\n") < TEST:
            raise ValueError("Invalid ETT file")
        path.write_bytes(body)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        assert next(rows) == "date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT".split(",")
        raw = np.array([row[1:] for row in rows], dtype=np.float64)[:TEST]
    if raw.shape != (TEST, CHANNELS) or not np.isfinite(raw).all():
        raise ValueError("Expected 14,400 complete hourly readings with 7 channels")
    mu, std = raw[:TRAIN].mean(0), raw[:TRAIN].std(0)
    return torch.tensor((raw - mu) / std, dtype=torch.float32)


def build(name, seed, raw=False):
    torch.manual_seed(seed)
    width = WIDTH[name]
    cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=CHANNELS, moving_avg=25,
                          task_name="long_term_forecast", d_model=width, d_ff=2*width)
    ae = None
    if not raw:
        ae = AutoEncoder(cfg)
        file, = (ROOT / "checkpoints").glob(f"AutoEncoder_MLP_MAE_{name}_AE_*/checkpoint.pth")
        ae.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        ae.eval().requires_grad_(False)
        cfg.enc_in = width
    return ae, Model(cfg)


def windows(series, left, right):
    """Forecast origins in [left,right), with targets fully inside that partition."""
    if left < L or right > len(series) or right-left < H:
        raise ValueError("Invalid forecast boundaries")
    return series[left-L:right].unfold(0, L+H, 1).transpose(1, 2)


@torch.no_grad()
def evaluate(ae, model, z, x):
    model.eval()
    squared = absolute = count = 0
    for ib, target in zip(z.split(BATCH), x.split(BATCH)):
        pred = model(ib[:, :L], None, None, None)
        error = (ae.decode(pred) if ae else pred) - target[:, L:]
        squared += error.square().sum(dtype=torch.float64).item()
        absolute += error.abs().sum(dtype=torch.float64).item()
        count += error.numel()
    return squared / count, absolute / count


def train(name, seed, epochs, raw, out):
    x = load_hourly(name)
    ae, model = build(name, seed, raw)
    # 式 (1) 冻结的逐时刻 MLP 可预先编码各时刻，窗口之间不会交换信息。
    with torch.no_grad():
        z = ae.encode(x) if ae else x
    training = windows(z, L, TRAIN)
    validation = windows(z, TRAIN, VALID), windows(x, TRAIN, VALID)
    optim = torch.optim.Adam(model.parameters(), lr=0.0003)
    run = f"{name}_{'raw' if raw else 'latent'}_{seed}"
    path = out / (run + ".pt")
    best = float("inf")
    history = []
    print(f"{run}: train={len(training)} val={len(validation[0])} device=cpu", flush=True)
    for epoch in range(1, epochs+1):
        model.train()
        lr = 0.00015 * (1 + math.cos(math.pi * (epoch-1) / epochs))
        optim.param_groups[0]["lr"] = lr
        for idx in torch.randperm(len(training)).split(BATCH):
            if len(idx) < BATCH:  # follow upstream train drop_last
                break
            batch = training[idx]
            # 论文式 (3) 仅历史 720 小时参与预测。后 96 小时仅计算式 (5)。
            pred = model(batch[:, :L], None, None, None)
            target = batch[:, L:]
            loss = compute_latent_loss(pred, target, 10., 15.)[0] if ae else F.mse_loss(pred, target)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        mse, mae = evaluate(ae, model, *validation)
        history.append(dict(epoch=epoch, lr=lr, val_mse=mse, val_mae=mae))
        if mse < best:
            best, best_epoch = mse, epoch
            torch.save(model.state_dict(), path)
        print(f"{run} epoch={epoch:3} val_MSE={mse:.6f} best={best_epoch}", flush=True)
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    test_z, test_x = windows(z, VALID, TEST), windows(x, VALID, TEST)
    mse, mae = evaluate(ae, model, test_z, test_x)
    record = dict(dataset=name, seed=seed, mode="raw" if raw else "latent",
                  max_epochs=epochs, best_epoch=best_epoch, n_test=len(test_x),
                  mse=mse, mae=mae, history=history)
    (out / (run + ".json")).write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print(f"TEST {run} n={len(test_x)} MSE={mse:.6f} MAE={mae:.6f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", choices=WIDTH, default=list(WIDTH))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--mode", choices=["raw","latent","both"], default="both")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=CACHE)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    print("PyTorch", torch.__version__, "NumPy", np.__version__, flush=True)
    for seed in args.seeds:
        for name in args.data:
            for raw in ([False, True] if args.mode == "both" else [args.mode=="raw"]):
                train(name, seed, args.epochs, raw, args.out)


if __name__ == "__main__":
    main()
