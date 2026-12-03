import numpy as np
import pandas as pd
from scipy import stats


def diagnose_usdjpy_structure(df: pd.DataFrame) -> None:
    """
    检验 USD/JPY 1H 是否存在显著的趋势延续性(方差比/Hurst)与支撑阻力记忆(事件研究法)
    """
    c = df["Close"].values
    h = df["High"].values
    l = df["Low"].values
    r1 = np.diff(np.log(c))

    print("=" * 80)
    print("一、 USD/JPY 1H 趋势特征显著性检验 (Lo-MacKinlay 异方差稳健方差比 + Hurst 指数)")
    print("=" * 80)
    mu = r1.mean()
    n = len(r1)
    var1 = np.sum((r1 - mu) ** 2) / (n - 1)

    for q in [4, 8, 24, 48, 120]:
        rq = np.log(c[q:]) - np.log(c[:-q])
        varq = np.sum((rq - q * mu) ** 2) / (q * (n - q + 1) * (1 - q / n))
        vr = varq / var1

        # 异方差稳健渐近方差 theta
        delta = np.zeros(q - 1)
        den = (np.sum((r1 - mu) ** 2)) ** 2
        for j in range(1, q):
            num = np.sum(((r1[j:] - mu) ** 2) * ((r1[:-j] - mu) ** 2))
            delta[j - 1] = n * num / den
        weights = (2 * (q - np.arange(1, q)) / q) ** 2
        theta = np.sum(weights * delta)

        z_stat = np.sqrt(n) * (vr - 1.0) / np.sqrt(theta)
        p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        if vr > 1 and p_val < 0.05:
            regime = "显著趋势延续 (动量特征)"
        elif vr < 1 and p_val < 0.05:
            regime = "显著均值回归 (震荡特征)"
        else:
            regime = "统计上接近随机游走"
        print(f"尺度 q={q:3d}H | VR={vr:.4f} | Z值={z_stat:+.2f} | p值={p_val:.4f} --> {regime}")

    # R/S 重标极差法估算 Hurst 指数
    lags = [12, 24, 48, 96, 192, 384]
    rs_vals = []
    for lag in lags:
        chunks = len(r1) // lag
        rs_chunk = []
        for i in range(chunks):
            seg = r1[i * lag : (i + 1) * lag]
            dev = np.cumsum(seg - seg.mean())
            rs_chunk.append((dev.max() - dev.min()) / (seg.std(ddof=1) + 1e-12))
        rs_vals.append(np.mean(rs_chunk))
    hurst = np.polyfit(np.log(lags), np.log(rs_vals), 1)[0]
    print(f"全局 Hurst 指数 H = {hurst:.4f}  (>0.52 趋势记忆, ≈0.50 随机游走, <0.48 均值回归)")

    print("\n" + "=" * 80)
    print("二、 USD/JPY 1H 支撑/阻力位反应显著性检验 (严格无未来函数事件研究)")
    print("=" * 80)
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr24 = pd.Series(tr).rolling(24, min_periods=1).mean().values + 1e-8

    pivot_k = 12  # 左右各12小时确认波段高低点
    s_h, s_l = pd.Series(h), pd.Series(l)
    is_piv_h = (s_h == s_h.rolling(2 * pivot_k + 1, center=True).max()).values
    is_piv_l = (s_l == s_l.rolling(2 * pivot_k + 1, center=True).min()).values

    horizon = 8
    lookback = 480  # 回溯过去 20 个交易日确认过的波段高低点
    res_reject_rets, sup_bounce_rets = [], []

    for t in range(lookback, len(c) - horizon):
        end_p = t - pivot_k
        start_p = t - lookback
        piv_h_px = h[start_p:end_p][is_piv_h[start_p:end_p]]
        piv_l_px = l[start_p:end_p][is_piv_l[start_p:end_p]]

        # 当前收盘进入历史高低点 ±0.25 ATR 缓冲带
        near_res = np.any(np.abs(c[t] - piv_h_px) <= 0.25 * atr24[t])
        near_sup = np.any(np.abs(c[t] - piv_l_px) <= 0.25 * atr24[t])
        fwd_atr_move = (c[t + horizon] - c[t]) / atr24[t]

        if near_res and not near_sup:
            res_reject_rets.append(-fwd_atr_move)  # 遇阻回落记为正值
        elif near_sup and not near_res:
            sup_bounce_rets.append(fwd_atr_move)   # 触底反弹记为正值

    res_arr = np.array(res_reject_rets)
    sup_arr = np.array(sup_bounce_rets)
    p_res = stats.ttest_1samp(res_arr, 0.0)[1] if len(res_arr) > 10 else 1.0
    p_sup = stats.ttest_1samp(sup_arr, 0.0)[1] if len(sup_arr) > 10 else 1.0

    print(f"触及历史阻力带 ({len(res_arr):4d}次) -> 8H回落胜率: {(res_arr > 0).mean():.2%} | 平均回落幅度: {res_arr.mean():+.3f} ATR | p值={p_res:.4f}")
    print(f"触及历史支撑带 ({len(sup_arr):4d}次) -> 8H反弹胜率: {(sup_arr > 0).mean():.2%} | 平均反弹幅度: {sup_arr.mean():+.3f} ATR | p值={p_sup:.4f}")


def verify_half_retracement_scale_in(
    df: pd.DataFrame,
    swing_win: int = 72,
    spread_jpy: float = 0.015,  # USDJPY 典型点差+滑点约 1.5 pips (0.015 日元)
) -> pd.DataFrame:
    """
    严格无未来函数验证：'波段 1/2 最高点回撤加仓策略' (多头顺势示例)
    - 触发条件：滚动 swing_win 小时内低点 L0 先于高点 H1 出现，且有效波幅 (H1 - L0) >= 1.5 * ATR24
    - 分批建仓：从实时最高点 H1 回撤至 38.2% 建 1 份底仓；继续回撤至 50.0% (1/2位) 加仓 1 份
    - 风控退出：跌破波段起点 L0 (100%回撤) 全部硬止损；价格重返前高 H1 全部止盈
    """
    c = df["Close"].values
    h = df["High"].values
    l = df["Low"].values
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr24 = pd.Series(tr).rolling(24, min_periods=1).mean().values

    trades = []
    in_pos = False
    l0 = h1 = entry1 = entry2 = 0.0
    added_half = False
    entry_bar = 0

    for t in range(swing_win, len(df)):
        if not in_pos:
            win_l = l[t - swing_win : t]
            win_h = h[t - swing_win : t]
            idx_l = int(np.argmin(win_l))
            idx_h = int(np.argmax(win_h))
            curr_l0 = float(win_l[idx_l])
            curr_h1 = float(win_h[idx_h])
            span = curr_h1 - curr_l0

            lvl_382 = curr_h1 - 0.382 * span
            if idx_l < idx_h and span >= 1.5 * atr24[t] and l[t] <= lvl_382 < h[t]:
                in_pos = True
                l0, h1 = curr_l0, curr_h1
                entry1 = lvl_382
                added_half = False
                entry_bar = t
        else:
            span = h1 - l0
            lvl_500 = h1 - 0.500 * span

            # 1. 优先检查是否触及 L0 硬止损 (保守撮合假设)
            if l[t] <= l0:
                pnl1 = (l0 - entry1) - spread_jpy
                pnl2 = ((l0 - entry2) - spread_jpy) if added_half else 0.0
                trades.append(
                    {
                        "Entry_Time": df.index[entry_bar],
                        "Exit_Time": df.index[t],
                        "Hold_Hours": t - entry_bar,
                        "Scaled_Half": added_half,
                        "Net_Pips": round((pnl1 + pnl2) * 100.0, 2),
                        "Exit_Reason": "跌破起点L0止损",
                    }
                )
                in_pos = False
                continue

            # 2. 检查是否触及 1/2 (50%) 回撤加仓位
            if not added_half and l[t] <= lvl_500:
                entry2 = lvl_500
                added_half = True

            # 3. 检查是否重返最高点 H1 止盈
            if h[t] >= h1:
                pnl1 = (h1 - entry1) - spread_jpy
                pnl2 = ((h1 - entry2) - spread_jpy) if added_half else 0.0
                trades.append(
                    {
                        "Entry_Time": df.index[entry_bar],
                        "Exit_Time": df.index[t],
                        "Hold_Hours": t - entry_bar,
                        "Scaled_Half": added_half,
                        "Net_Pips": round((pnl1 + pnl2) * 100.0, 2),
                        "Exit_Reason": "重返前高H1止盈",
                    }
                )
                in_pos = False

    t_df = pd.DataFrame(trades)
    print("\n" + "=" * 80)
    print("三、 '波段 1/2 最高点回撤加仓策略' 独立回测验证 (无未来函数 + 硬止损)")
    print("=" * 80)
    if len(t_df) > 0:
        win_rate = (t_df["Net_Pips"] > 0).mean()
        wins = t_df.loc[t_df["Net_Pips"] > 0, "Net_Pips"]
        losses = t_df.loc[t_df["Net_Pips"] <= 0, "Net_Pips"]
        pf = wins.sum() / (abs(losses.sum()) + 1e-8)
        print(f"累计有效波段: {len(t_df)} 次 | 触发1/2加仓占比: {t_df['Scaled_Half'].mean():.2%} | 平均持仓: {t_df['Hold_Hours'].mean():.1f} 小时")
        print(f"综合胜率: {win_rate:.2%} | 盈亏比 (Profit Factor): {pf:.2f} | 单笔平均净收益: {t_df['Net_Pips'].mean():+.2f} pips | 累计净点数: {t_df['Net_Pips'].sum():+.1f} pips")
    else:
        print("当前数据周期内无满足波幅门槛的触发记录。")
    return t_df


if __name__ == "__main__":
    # 替换为你的 USD/JPY 1小时线 CSV 文件路径
    USDJPY_CSV = r"USDJPY1H.csv"
    df_jpy = pd.read_csv(USDJPY_CSV)
    time_col = "Time" if "Time" in df_jpy.columns else df_jpy.columns[0]
    df_jpy[time_col] = pd.to_datetime(df_jpy[time_col])
    df_jpy = df_jpy.set_index(time_col).sort_index()

    diagnose_usdjpy_structure(df_jpy)
    trade_ledger = verify_half_retracement_scale_in(df_jpy, swing_win=72, spread_jpy=0.015)