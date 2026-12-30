"""Budgeted counterfactual repair for a pointwise AE and shared DLinear."""
import torch


@torch.no_grad()
def response(model):
    """Return W[h,t] including the replicated endpoints of the moving average."""
    if model.individual:
        raise ValueError("The rank-one update requires shared DLinear weights")
    # 将每一列看成一个独立的单位脉冲。M 是包含边界复制的趋势算子。
    eye = torch.eye(model.seq_len, device=model.Linear_Trend.weight.device,
                    dtype=model.Linear_Trend.weight.dtype)
    residual, trend = model.decompsition(eye.unsqueeze(0))
    # W = W_s (I - M) + W_t M。前后两次预测的偏置相同，在求差时抵消。
    return model.Linear_Seasonal.weight @ residual[0] + model.Linear_Trend.weight @ trend[0]


def candidates(x, threshold):
    """One channel per interior timestamp. Threshold is measured in train-set SD."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    diff1, diff2 = x[:, 1:-1] - x[:, :-2], x[:, 1:-1] - x[:, 2:]
    # 左右邻居必须都在历史窗口内部，且中间值必须是局部极值。
    evidence = torch.where(diff1 * diff2 > 0, torch.minimum(diff1.abs(), diff2.abs()), 0.)
    peak, channel = evidence.max(-1)
    b, t = torch.where(peak >= threshold)
    t = t + 1
    c = channel[b, t-1]
    replacement = (x[b, t-1, c] + x[b, t+1, c]) / 2
    return b, t, c, replacement


@torch.no_grad()
def forecasts(x, ae, model, w, budget=4, threshold=3.0):
    """Score each candidate without future readings or the corruption mask.

    All variants operate on the same original x. Candidate hours are distinct,
    so selected latent increments add exactly before the nonlinear decoder.
    """
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    z = ae.encode(x)
    future = model(z, None, None, None)  # paper (3)
    base = ae.decode(future)             # paper (4)
    b, t, c, value = candidates(x, threshold)
    corrected = x[b, t].clone()
    corrected[torch.arange(len(b), device=x.device), c] = value
    dz = ae.encode(corrected) - z[b, t]
    # 单点反事实。更新一个时刻的读数只会改变该时刻的编码。
    # 通过 W[:,t] 与 Δz_t 的外积，直接计算整段预测状态的改变量。
    increments = w.T[t, :, None] * dz[:, None, :]
    amp = (x[b, t, c] - value).abs()
    # 只在解码后计算影响，保留不同测量通道对同一隐状态的不同响应。
    effect = (ae.decode(future[b] + increments) - base[b]).square().mean((1, 2))
    scores = {"amplitude": amp, "time_weight": w.T[t].square().sum(1),
              "weight_amplitude": w.T[t].square().sum(1) * amp.square(),
              "latent_change": increments.square().mean((1, 2)), "impact": effect}
    selected = {"untouched": torch.zeros_like(b, dtype=torch.bool),
                "all": torch.ones_like(b, dtype=torch.bool)}
    for method, score in scores.items():
        # 把每个候选的分数放回所属窗口，按行截取相同的维修预算。
        grid = x.new_full(x.shape[:2], -torch.inf)
        grid[b, t] = score
        chosen = grid.argsort(dim=1, descending=True, stable=True)[:, :budget]
        keep = torch.zeros_like(grid, dtype=torch.bool).scatter_(1, chosen, True)
        selected[method] = keep[b, t]
    pred = {"untouched": base}
    for method, pick in selected.items():
        if method == "untouched":
            continue
        updated = future.clone()
        updated.index_add_(0, b[pick], increments[pick])
        pred[method] = ae.decode(updated)
    return pred, (b, t, c, value), scores, selected
