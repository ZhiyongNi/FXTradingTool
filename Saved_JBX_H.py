import numpy as np
import pandas as pd
import torch

from JBX_H import (
    HourlyJBXCNN,
    load_hourly_fx_csv,
    build_hourly_dataset,
    compute_dual_thresholds,
    export_and_print_signal_details,
)


def evaluate_existing_weights(
    csv_path: str,
    weight_path: str,
    train_ratio: float = 0.70,
    embargo_bars: int = 72,
    bull_q: float = 0.85,
    bear_q: float = 0.15,
    neutral_line: float = 0.50,
    spread_pips: float = 0.4,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 加载已保存的 .pt 权重与配置（不重新训练）
    checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]
    window_size = int(cfg["window_size"])
    ma_window = int(cfg["ma_window"])
    horizon = int(cfg["horizon"])
    feat_dim = int(cfg["feat_dim"])

    models = []
    for sd in checkpoint["state_dicts"]:
        m = HourlyJBXCNN(in_channels=1, feat_dim=feat_dim, dropout_p=0.5).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    # 2. 读取行情并还原完全一致的样本外测试集切分
    raw_1h = load_hourly_fx_csv(csv_path)
    X_imgs, y_labels, valid_times, fwd_rets = build_hourly_dataset(
        df=raw_1h,
        window_size=window_size,
        horizon=horizon,
        ma_window=ma_window,
        min_move_pips=3.0,
    )

    test_start = int(len(X_imgs) * train_ratio) + embargo_bars
    X_test, y_test = X_imgs[test_start:], y_labels[test_start:]
    dates_test = valid_times[test_start:]
    rets_test = fwd_rets[test_start:]

    # 3. 无梯度前向推理（约 1 秒完成）
    x_test_t = torch.from_numpy(X_test).to(device)
    probs_ensemble = np.zeros(len(X_test), dtype=np.float32)
    with torch.no_grad():
        for m in models:
            probs_ensemble += torch.sigmoid(m(x_test_t)).cpu().numpy() / len(models)

    oos_df = pd.DataFrame(
        {
            "Actual_Up": y_test,
            "Fwd_Ret": rets_test,
            "Pred_Prob_Up": probs_ensemble,
        },
        index=dates_test,
    )

    # 4. 应用“绝对中性线 + 分位数”双门槛诊断并导出明细
    bull_th, bear_th, bull_q_val, bear_q_val = compute_dual_thresholds(
        oos_df["Pred_Prob_Up"], bull_q=bull_q, bear_q=bear_q, neutral_line=neutral_line
    )
    bull_sig = oos_df[(oos_df["Pred_Prob_Up"] >= bull_th) & (oos_df["Pred_Prob_Up"] > neutral_line)]
    bear_sig = oos_df[(oos_df["Pred_Prob_Up"] <= bear_th) & (oos_df["Pred_Prob_Up"] < neutral_line)]

    print(f"\n=== 已加载权重 [{weight_path}] 样本外双门槛诊断 (测试样本: {len(oos_df)}) ===")
    print(f"看多信号 (> max(Q{int(bull_q*100)}={bull_q_val:.4f}, {neutral_line}) = {bull_th:.4f}): 触发 {len(bull_sig)} 次"
          + (f" | 胜率 = {bull_sig['Actual_Up'].mean():.2%} | 平均收益 = {bull_sig['Fwd_Ret'].mean()*10000:.2f}" if len(bull_sig) > 0 else ""))
    print(f"看空信号 (< min(Q{int(bear_q*100)}={bear_q_val:.4f}, {neutral_line}) = {bear_th:.4f}): 触发 {len(bear_sig)} 次"
          + (f" | 胜率 = {(1 - bear_sig['Actual_Up']).mean():.2%} | 平均收益 = {-bear_sig['Fwd_Ret'].mean()*10000:.2f}" if len(bear_sig) > 0 else ""))

    export_and_print_signal_details(
        raw_1h=raw_1h,
        oos_df=oos_df,
        horizon=horizon,
        use_quantile=True,
        bull_param=bull_q,
        bear_param=bear_q,
        neutral_line=neutral_line,
        spread_pips=spread_pips,
    )
    return oos_df


if __name__ == "__main__":
    evaluate_existing_weights(
        csv_path=r"USDJPY1H.csv",
        weight_path=r"jbx_usdcnh_1h_20261202.pt",
        bull_q=0.85,
        bear_q=0.15,
        neutral_line=0.50,
        spread_pips=0.0,
    )