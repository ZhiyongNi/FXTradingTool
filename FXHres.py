import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from math import factorial


# ==============================================================================
# 1. 核心熵值算子（单窗口计算）
# ==============================================================================
def calc_fixed_bin_shannon_entropy(pips_changes: np.ndarray, bins: np.ndarray) -> float:
    """
    计算单个滚动窗口的归一化固定分箱香农熵 H_sh ∈ [0, 1]
    必须使用固定基点分箱（Fixed Bins），才能捕捉央行维稳导致的波动率压缩效应。
    """
    valid = pips_changes[~np.isnan(pips_changes)]
    if len(valid) == 0:
        return np.nan
    counts, _ = np.histogram(valid, bins=bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    k_bins = len(bins) - 1
    h = -np.sum(probs * np.log(probs))
    return float(h / np.log(k_bins))


def calc_permutation_entropy(prices: np.ndarray, m: int = 3, tau: int = 1) -> float:
    """
    计算单个滚动窗口的归一化排列熵 (Bandt & Pompe, 2002) H_pe ∈ [0, 1]
    工程细节：使用 kind='mergesort' 稳定排序，确保相邻收盘价相等时按时间先后顺序破平局（Tie-breaking）。
    """
    valid = prices[~np.isnan(prices)]
    n = len(valid)
    span = (m - 1) * tau + 1
    if n < span:
        return np.nan

    # 构造时间延迟嵌入矩阵: shape = (n - (m - 1) * tau, m)
    idx = np.arange(m) * tau + np.arange(n - (m - 1) * tau)[:, None]
    windows = valid[idx]

    # 提取序数排列模式 (Ordinal Patterns) 并统计频次
    patterns = np.argsort(windows, axis=1, kind="mergesort")
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    probs = counts / counts.sum()

    h = -np.sum(probs * np.log(probs))
    return float(h / np.log(factorial(m)))


# ==============================================================================
# 2. 滚动指标计算与 Z-Score 状态识别主引擎
# ==============================================================================
def compute_usdcny_entropy_regimes(
    df: pd.DataFrame,
    price_col: str = "Close",
    fixing_col: str | None = "Fixing",
    entropy_window: int = 60,
    z_window: int = 252,
    pip_bins: list[float] | None = None,
    pe_m: int = 3,
    pe_tau: int = 1,
) -> pd.DataFrame:
    """
    参数说明:
      df             : 以 DatetimeIndex 为索引的行情 DataFrame，至少包含收盘价列
      price_col      : 即期收盘价列名（如 'Close'）
      fixing_col     : 央行中间价列名（如 'Fixing'），若无则自动跳过残差熵计算
      entropy_window : 熵值计算滚动窗口（默认 60 个交易日 ≈ 1个季度）
      z_window       : Z-Score 与分位数回溯窗口（默认 252 个交易日 ≈ 1年）
      pip_bins       : 固定基点分箱边界（单位：pips，1 pip = 0.0001）
      pe_m           : 排列熵嵌入维数（日线推荐 m=3 或 4）
      pe_tau         : 排列熵时间延迟（默认 tau=1）
    """
    out = df.sort_index().copy()

    if pip_bins is None:
        # 7档固定基点分箱：覆盖极窄维稳（±5 pips）到极端冲击（±50 pips 以上）
        pip_bins = [-np.inf, -50.0, -20.0, -5.0, 5.0, 20.0, 50.0, np.inf]
    bins_arr = np.asarray(pip_bins, dtype=float)

    # 1. 日度变化点数 (pips)
    out["delta_pips"] = out[price_col].diff() * 10000.0

    # 2. 滚动固定分箱香农熵（测度幅度集中度）
    out["H_shannon"] = (
        out["delta_pips"]
        .rolling(window=entropy_window, min_periods=entropy_window)
        .apply(lambda x: calc_fixed_bin_shannon_entropy(x, bins_arr), raw=True)
    )

    # 3. 滚动排列熵（测度路径序列规律性）
    out["H_perm"] = (
        out[price_col]
        .rolling(window=entropy_window, min_periods=entropy_window)
        .apply(lambda x: calc_permutation_entropy(x, m=pe_m, tau=pe_tau), raw=True)
    )

    # 4. 进阶指标：中间价偏离残差熵（检测即期试探并偏离中间价中枢的领先信号）
    if fixing_col and fixing_col in out.columns:
        out["fixing_spread_pips"] = (out[price_col] - out[fixing_col]) * 10000.0
        out["H_fixing_res"] = (
            out["fixing_spread_pips"]
            .diff()
            .rolling(window=entropy_window, min_periods=entropy_window)
            .apply(lambda x: calc_fixed_bin_shannon_entropy(x, bins_arr), raw=True)
        )

    # 5. 滚动 Z-Score 与 1 年期历史分位数
    min_z_periods = max(30, entropy_window // 2)
    for col in ["H_shannon", "H_perm"]:
        roll_mean = out[col].rolling(window=z_window, min_periods=min_z_periods).mean()
        roll_std = out[col].rolling(window=z_window, min_periods=min_z_periods).std(ddof=1)
        out[f"{col}_z"] = (out[col] - roll_mean) / roll_std.replace(0.0, np.nan)
        out[f"{col}_pct"] = (
            out[col].rolling(window=z_window, min_periods=min_z_periods).rank(pct=True)
        )

    # 6. 极值异动预警标记（相对过去 252 日的统计偏离）
    out["Low_Entropy_Alert"] = (out["H_shannon_z"] < -1.5) | (out["H_perm_z"] < -1.5)
    out["High_Entropy_Alert"] = (out["H_shannon_z"] > 1.5) | (out["H_perm_z"] > 1.5)

    # 7. 双熵四象限状态分类（兼顾绝对物理阈值与相对 Z-Score 偏移）
    def classify_regime(row: pd.Series) -> str:
        h_sh, h_pe = row["H_shannon"], row["H_perm"]
        z_sh, z_pe = row["H_shannon_z"], row["H_perm_z"]

        if pd.isna(h_sh) or pd.isna(h_pe):
            return "Insufficient_Data"

        # 象限 4：高波无序 / 冲击态（幅度高度分散，优先判定）
        if h_sh > 0.85 or (not pd.isna(z_sh) and z_sh > 1.5 and h_sh > 0.78):
            return "Regime_4_HighVol_Chaos"

        # 象限 2：单边趋势延续态（路径高度单调有序，排列熵显著塌陷）
        if h_pe < 0.65 or (not pd.isna(z_pe) and z_pe < -1.5 and h_pe < 0.75):
            return "Regime_2_Directional_Trend"

        # 象限 1：政策强维稳 / 低熵蓄能态（波幅被高度压缩，微幅波动呈白噪声）
        if (h_sh < 0.62 or (not pd.isna(z_sh) and z_sh < -1.5)) and h_pe >= 0.80:
            return "Regime_1_Pinned_LowVol"

        # 象限 3：规则化箱体震荡态（折返形态占优）
        if 0.65 <= h_pe < 0.85:
            return "Regime_3_Range_Bound"

        return "Normal_Transitional"

    out["Regime"] = out.apply(classify_regime, axis=1)
    return out


# ==============================================================================
# 3. 交易台可视化面板（即期状态着色 + 双熵曲线 + 滚动 Z-Score 阈值线）
# ==============================================================================
def plot_entropy_dashboard(res_df: pd.DataFrame, price_col: str = "Close") -> None:
    df_plot = res_df.dropna(subset=["H_shannon", "H_perm"]).copy()

    regime_colors = {
        "Regime_1_Pinned_LowVol": "#4A90E2",     # 蓝色：政策强维稳/低熵蓄能
        "Regime_2_Directional_Trend": "#2ECC71", # 绿色：单边趋势延续
        "Regime_3_Range_Bound": "#F1C40F",       # 黄色：规则化箱体震荡
        "Regime_4_HighVol_Chaos": "#E74C3C",     # 红色：高波无序冲击
        "Normal_Transitional": "#BDC3C7",        # 灰色：常态过渡
    }

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True, gridspec_kw={"height_ratios": [1.4, 1, 1, 1.1]})
    plt.subplots_adjust(hspace=0.18)

    # Panel 1: USD/CNY Spot & Regime Background Shading
    ax0 = axes[0]
    ax0.plot(df_plot.index, df_plot[price_col], color="#1F2937", linewidth=1.4, label="USD/CNY Spot")
    for i in range(len(df_plot) - 1):
        reg = df_plot["Regime"].iloc[i]
        ax0.axvspan(
            df_plot.index[i],
            df_plot.index[i + 1],
            color=regime_colors.get(reg, "#FFFFFF"),
            alpha=0.22,
            linewidth=0,
        )
    ax0.set_ylabel("USD/CNY")
    ax0.set_title("USD/CNY Information Entropy & Regime Monitor (60D Entropy / 252D Z-Score)", fontsize=12, fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Fixed-Bin Shannon Entropy
    ax1 = axes[1]
    ax1.plot(df_plot.index, df_plot["H_shannon"], color="#2563EB", linewidth=1.3, label="Shannon Entropy (H_sh)")
    if "H_fixing_res" in df_plot.columns:
        ax1.plot(df_plot.index, df_plot["H_fixing_res"], color="#9333EA", linewidth=1.0, linestyle="--", alpha=0.85, label="Fixing-Residual Entropy")
    ax1.axhline(0.62, color="#2563EB", linestyle=":", alpha=0.7, label="Pinned Threshold (0.62)")
    ax1.axhline(0.85, color="#DC2626", linestyle=":", alpha=0.7, label="Chaos Threshold (0.85)")
    ax1.set_ylabel("H_shannon")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="upper left", fontsize=8, ncol=2)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Permutation Entropy
    ax2 = axes[2]
    ax2.plot(df_plot.index, df_plot["H_perm"], color="#059669", linewidth=1.3, label="Permutation Entropy (H_pe, m=3)")
    ax2.axhline(0.65, color="#059669", linestyle=":", alpha=0.7, label="Trend Threshold (0.65)")
    ax2.axhline(0.85, color="#D97706", linestyle=":", alpha=0.7, label="Random Threshold (0.85)")
    ax2.set_ylabel("H_perm")
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="upper left", fontsize=8, ncol=3)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel 4: Rolling Z-Scores
    ax3 = axes[3]
    ax3.plot(df_plot.index, df_plot["H_shannon_z"], color="#2563EB", linewidth=1.2, label="Z(H_shannon)")
    ax3.plot(df_plot.index, df_plot["H_perm_z"], color="#059669", linewidth=1.2, alpha=0.85, label="Z(H_perm)")
    ax3.axhline(1.5, color="#DC2626", linestyle="--", linewidth=0.9, label="+1.5σ (High Entropy)")
    ax3.axhline(-1.5, color="#2563EB", linestyle="--", linewidth=0.9, label="-1.5σ (Low Entropy)")
    ax3.axhline(0.0, color="#6B7280", linestyle="-", linewidth=0.6)
    ax3.set_ylabel("Z-Score (252D)")
    ax3.legend(loc="upper left", fontsize=8, ncol=4)
    ax3.grid(True, linestyle="--", alpha=0.35)

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 4. 运行入口：读取实盘 CSV 或运行仿真验证
# ==============================================================================
if __name__ == "__main__":
    # --- 方式 A：接入实盘历史数据（取消注释即可使用） ---
    # 假设 CSV 包含列: Date, Close, Fixing (可选)
    raw_df = pd.read_csv("usdcny_history.csv", parse_dates=["Date"], index_col="Date")

    # --- 方式 B：生成四阶段典型 USD/CNY 走势用于代码验证 ---
    #np.random.seed(2026)
    #dates = pd.bdate_range("2024-01-02", periods=600)
    # 阶段1: 政策强维稳 -> 阶段2: 单边趋势 -> 阶段3: 高波冲击 -> 阶段4: 当前窄幅低波
    #rets = np.concatenate([
        #np.random.normal(0.0, 7.0, 150),
        #np.random.normal(14.0, 7.0, 150),
        #np.random.normal(0.0, 48.0, 150),
        #np.random.normal(-1.0, 6.0, 150),
    #])
    #spot = 6.7500 + np.cumsum(rets) / 10000.0
    #fixing = spot - np.random.normal(0.0, 4.0, len(spot)) / 10000.0
    #raw_df = pd.DataFrame({"Close": spot, "Fixing": fixing}, index=dates)

    # 执行计算
    result = compute_usdcny_entropy_regimes(
        df=raw_df,
        price_col="Close",
        fixing_col="Fixing",
        entropy_window=60,
        z_window=252,
    )

    # 打印最新 5 个交易日诊断报告
    cols_to_show = ["Close", "H_shannon", "H_shannon_z", "H_perm", "H_perm_z", "Regime"]
    print("=== 最新交易日 USD/CNY 信息熵状态诊断 ===")
    print(result[cols_to_show].tail(5).round(4))

    # 绘制四联监控图表
    plot_entropy_dashboard(result, price_col="Close")