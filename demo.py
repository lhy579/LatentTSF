"""Open this file in VS Code and run it with the course Python interpreter."""
import torch
from course.train import ROOT, L, VALID, TEST, load_hourly, windows, build
from course.repair import forecasts, response
from course.evaluate import inject

LABELS = {"untouched":"保留原输入","amplitude":"按尖峰幅度","weight_amplitude":"时间权重与幅度",
          "impact":"按解码后影响","all":"全部修复（不设上限）"}


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    ae, model = build("ETTh1",42)
    path = ROOT/"evidence"/"ETTh1_latent_42.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    frames = windows(load_hourly("ETTh1"),VALID,TEST)[:32]
    history = frames[:,:L]
    x, _ = inject(history,12,8.,torch.Generator().manual_seed(2026))
    pred,(b,t,c,value),scores,picks = forecasts(x,ae,model,response(model))
    print("ETTh1  首个测试窗口  |  720 小时历史  |  预测未来 96 小时")
    print("在历史中加入 12 处 ±8σ 人工尖峰。选点程序看不到污染位置或未来读数。")
    print("小时索引   通道     绝对改变量     预测变化分数     幅度法   影响法")
    channels = "HUFL HULL MUFL MULL LUFL LULL OT".split()
    for i in (b==0).nonzero().flatten().tolist():
        print(f"{t[i]:>5}      {channels[c[i]]:<5}       {scores['amplitude'][i]:.4f}       "
              f"{scores['impact'][i]:.7f}          {int(picks['amplitude'][i])}        {int(picks['impact'][i])}")
    print("\n1 代表选中。以下展示前 32 个窗口的平均值，完整 2,785 窗口见 report.md。")
    ref = ae.decode(model.forecast(ae.encode(history)))
    for key,label in LABELS.items():
        mse=(pred[key]-frames[:,L:]).square().mean().item()
        drift=(pred[key]-ref).square().mean().item()
        print(f"{label}    预测 MSE = {mse:.6f}    漂移 = {drift:.7f}")
    # Independent check: actually replace all selected readings, then redo the whole forecast.
    m = picks["impact"]
    fixed = x.clone()
    fixed[b[m],t[m],c[m]] = value[m]
    full = ae.decode(model.forecast(ae.encode(fixed)))
    torch.testing.assert_close(pred["impact"],full,atol=1e-5,rtol=1e-5)
    print(f"\n增量更新与完整重跑校验通过。最大绝对差为 {(full-pred['impact']).abs().max():.2e}。")


if __name__ == "__main__":
    main()
