import os

# 必须在 import torch 之前执行：彻底屏蔽 CUDA，防止唤醒故障的 RTX 3080
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

import gc
import hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 保持与训练一致的严格 FP32 精度设置
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("highest")
torch.set_num_threads(8)

DEVICE = torch.device("cpu")

# ==============================================================================
# 1. 路径与推理参数配置（适配 JBX_USDJPY_1h4h_jst_dual_20261204.pt）
# ==============================================================================
WEIGHT_PATH = Path(r"JBX_USDJPY_1h4h_jst_dual_20261204.pt")
MARKET_DATA_PATH = Path(r"USDJPY1H.20261201.csv")

# 导出文件路径
HIST_OUTPUT_CSV = Path(r"USDJPY1H_4H_jst_infer_20261201.csv")
BRANCH_OUTPUT_CSV = Path(r"USDJPY1H_4H_jst_next_hour_branches.csv")

# 历史区间推理设置
INFER_START = "2026-12-01 00:00:00"   # 历史纯样本外推理起始时间
WARMUP_BARS = 600                     # 预热保留的1H K线根数（必须 >= 288 满足 72根4H窗口 + 20日JST基准）
BATCH_SIZE = 128                      # 纯CPU推理批次大小
SPREAD_PIPS = 0.2                     # 点差扣除（pips）

# 下一小时“价格分支预测”参数设置
PIP_UNIT = 0.01                       # USD/JPY 1 pip = 0.01（若用于 USD/CNH 或 EUR/USD 请改为 0.0001）
BRANCH_PIP_MIN = -60                  # 向下模拟最大偏离（pips）
BRANCH_PIP_MAX = 60                   # 向上模拟最大偏离（pips）
BRANCH_PIP_STEP = 2                   # 价格扫描步长（pips），默认每 2 pips 一个分支，共 61 个分支
NEXT_BAR_TIME = None                  # 默认自动按最后一根K线 +1小时；若跨周末可手动填如 "2026-12-07 06:00:00"


# ==============================================================================
# 2. 工具函数：防 Excel 占用导出 & 小时级行情加载器
# ==============================================================================
def safe_to_csv(df: pd.DataFrame, target_path: Path) -> Path:
    """若目标 CSV 正被 Excel 打开占用，自动转存带时间戳的副本，防止程序中断"""
    try:
        df.to_csv(target_path, index=False, encoding="utf-8-sig")
        return target_path
    except PermissionError:
        alt_path = target_path.with_name(
            f"{target_path.stem}_{datetime.now():%H%M%S}{target_path.suffix}"
        )
        df.to_csv(alt_path, index=False, encoding="utf-8-sig")
        print(f"[导出提示] 原文件正被 Excel 占用，结果已自动转存至: {alt_path}", flush=True)
        return alt_path


def load_hourly_fx_data(filepath: Path) -> pd.DataFrame:
    if not filepath.exists():
        raise FileNotFoundError(
            f"找不到市场数据文件: {filepath}\n"
            f"请确认文件路径并修改脚本顶部的 MARKET_DATA_PATH。"
        )

    if filepath.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(filepath)
    else:
        try:
            df = pd.read_csv(filepath, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding="gbk")

    df.columns = [str(c).strip() for c in df.columns]
    rename_map = {
        "日期": "Datetime", "时间": "Datetime", "Date": "Datetime", "DATE": "Datetime", "Time": "Datetime",
        "开盘价": "Open", "开盘": "Open", "PX_OPEN": "Open", "OPEN": "Open",
        "最高价": "High", "最高": "High", "PX_HIGH": "High", "HIGH": "High",
        "最低价": "Low",  "最低": "Low",  "PX_LOW": "Low",   "LOW": "Low",
        "收盘价": "Close","收盘": "Close","PX_LAST": "Close", "CLOSE": "Close",
        "成交量": "Volume","Volume": "Volume","TickVolume": "Volume",
    }
    df = df.rename(columns=rename_map)

    if "Datetime" not in df.columns:
        raise ValueError(f"数据缺少时间列（Datetime / 时间 / Date），当前列名: {list(df.columns)}")

    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df = df.dropna(subset=["Datetime"]).drop_duplicates(subset=["Datetime"])
    df = df.set_index("Datetime").sort_index()

    req_cols = ["Open", "High", "Low", "Close"]
    for col in req_cols + (["Volume"] if "Volume" in df.columns else []):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 剔除完全无波动的周末幽灵K线（与训练预处理完全一致）
    df = df.dropna(subset=req_cols)
    df = df[(df["High"] - df["Low"]) > 0]
    return df


# ==============================================================================
# 3. 高分辨率三通道亚像素渲染器（含 1H JST 断层与东京盘带标记，与训练像素级一致）
# ==============================================================================
def render_precision_jbx_image(
    ohlc_window: np.ndarray,
    ma_fast: np.ndarray,
    ma_mid: np.ndarray,
    ma_slow: np.ndarray,
    act_window: np.ndarray,
    hours_window: np.ndarray,
    img_height: int = 128,
    mark_session_faults: bool = False,
    jst_hours_window: np.ndarray | None = None,
) -> np.ndarray:
    L = ohlc_window.shape[0]
    img_width = L * 3
    img = np.zeros((3, img_height, img_width), dtype=np.float32)

    price_h = int(round(img_height * 0.8125))
    act_h = img_height - price_h

    valid_prices = np.concatenate([
        ohlc_window[:, 1],
        ohlc_window[:, 2],
        ma_fast[~np.isnan(ma_fast)],
        ma_mid[~np.isnan(ma_mid)],
        ma_slow[~np.isnan(ma_slow)],
    ])
    p_max = float(np.max(valid_prices))
    p_min = float(np.min(valid_prices))
    p_span = max(p_max - p_min, 1e-8)

    act_cap = max(float(np.percentile(act_window, 95)), 1e-8)

    def draw_subpixel_point(ch: int, exact_r: float, col: int, intensity: float = 1.0) -> None:
        r_clipped = float(np.clip(exact_r, 0.0, price_h - 1.0))
        r0 = int(np.floor(r_clipped))
        r1 = min(r0 + 1, price_h - 1)
        w1 = r_clipped - r0
        w0 = 1.0 - w1
        if intensity * w0 > img[ch, r0, col]:
            img[ch, r0, col] = intensity * w0
        if intensity * w1 > img[ch, r1, col]:
            img[ch, r1, col] = intensity * w1

    def price_to_exact_row(p: float) -> float:
        return (p_max - p) / p_span * (price_h - 1)

    def act_to_row(a: float) -> int:
        ratio = min(max(a, 0.0) / act_cap, 1.0)
        r = int(np.round((img_height - 1) - ratio * (act_h - 1)))
        return int(np.clip(r, price_h, img_height - 1))

    for d in range(L):
        o, h, l, c = ohlc_window[d]
        col_o, col_m, col_c = 3 * d, 3 * d + 1, 3 * d + 2

        r_o = price_to_exact_row(o)
        r_h = price_to_exact_row(h)
        r_l = price_to_exact_row(l)
        r_c = price_to_exact_row(c)

        draw_subpixel_point(0, r_o, col_o, 1.0)
        draw_subpixel_point(0, r_c, col_c, 1.0)
        top_r, bot_r = min(r_h, r_l), max(r_h, r_l)
        r_top_int = int(np.clip(np.ceil(top_r), 0, price_h - 1))
        r_bot_int = int(np.clip(np.floor(bot_r), 0, price_h - 1))
        if r_bot_int >= r_top_int:
            img[0, r_top_int : r_bot_int + 1, col_m] = 1.0
        draw_subpixel_point(0, top_r, col_m, 1.0)
        draw_subpixel_point(0, bot_r, col_m, 1.0)

        if not np.isnan(ma_fast[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_fast[d]), col_o, 1.0)
        if not np.isnan(ma_mid[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_mid[d]), col_m, 1.0)
        if not np.isnan(ma_slow[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_slow[d]), col_c, 1.0)

        r_a = act_to_row(act_window[d])
        img[2, r_a:img_height, col_m] = 1.0
        rad = 2.0 * np.pi * (hours_window[d] / 24.0)
        img[2, 0:4, col_o] = float(0.5 * (np.sin(rad) + 1.0))
        img[2, 0:4, col_c] = float(0.5 * (np.cos(rad) + 1.0))

        # 1H 流专属：在 Channel 2 编码东京现货时段带及 JST 08:00 / 17:00 跨盘断层线
        if mark_session_faults and jst_hours_window is not None:
            jh = int(jst_hours_window[d])
            is_tokyo = 1.0 if (8 <= jh < 17) else 0.0
            img[2, 4:7, col_o : col_c + 1] = 0.75 if is_tokyo > 0.5 else 0.15
            if jh == 8:
                img[2, 8:price_h:2, col_o] = 1.0
            elif jh == 17:
                img[2, 9:price_h:2, col_c] = 0.85

    return img


# ==============================================================================
# 4. 因果 4H 合成器 & JST 断层/趋势破位风控判定器（兼容 Pandas 2.x/3.x 任意时间精度）
# ==============================================================================
def will_cross_jst_boundaries(
    curr_dt: pd.Timestamp,
    horizon_hours: int = 8,
    jst_offset_hours: int = 9,
) -> tuple[bool, bool]:
    """检测从 curr_dt 出发持有 horizon_hours 期间是否跨越 JST 08:00 或 JST 17:00"""
    cross_08 = False
    cross_17 = False
    for step in range(1, horizon_hours + 1):
        fut_jst = curr_dt + pd.Timedelta(hours=step + jst_offset_hours)
        if fut_jst.hour == 8:
            cross_08 = True
        elif fut_jst.hour == 17:
            cross_17 = True
    return cross_08, cross_17


def check_regime_veto(
    close_p: float,
    ma72: float,
    slope_pips: float,
    low_120: float,
    high_120: float,
    ret8h_pips: float,
) -> tuple[bool, bool, str]:
    """检测是否触发空头破位熔断（禁止逆势做多）或多头暴涨熔断（禁止逆势做空）"""
    veto_long = (close_p < ma72 and slope_pips < -15.0) or (close_p < low_120) or (ret8h_pips < -60.0)
    veto_short = (close_p > ma72 and slope_pips > 15.0) or (close_p > high_120) or (ret8h_pips > 60.0)

    reasons = []
    if veto_long:
        if close_p < ma72 and slope_pips < -15.0:
            reasons.append("跌破MA72且斜率<-15pips(禁多)")
        elif close_p < low_120:
            reasons.append("跌破120H新低(禁多)")
        else:
            reasons.append("8H暴跌超60pips(禁多)")
    if veto_short:
        if close_p > ma72 and slope_pips > 15.0:
            reasons.append("站上MA72且斜率>+15pips(禁空)")
        elif close_p > high_120:
            reasons.append("突破120H新高(禁空)")
        else:
            reasons.append("8H暴涨超60pips(禁空)")

    return bool(veto_long), bool(veto_short), "; ".join(reasons)


def prepare_1h_context_features(
    data: pd.DataFrame,
    ma_window_1h: int = 24,
    pip_mult: float = 100.0,
    jst_offset_hours: int = 9,
    horizon: int = 8,
) -> pd.DataFrame:
    """计算 1H 均线、JST 断层标签以及 9 维上下文特征所需的基础序列"""
    df = data.copy()
    fast_1h = max(4, ma_window_1h // 3)
    mid_1h = ma_window_1h
    slow_1h = ma_window_1h * 2

    df["MA_Fast"] = df["Close"].rolling(window=fast_1h, min_periods=1).mean()
    df["MA_Mid"] = df["Close"].rolling(window=mid_1h, min_periods=1).mean()
    df["MA_Slow"] = df["Close"].rolling(window=slow_1h, min_periods=1).mean()
    df["MA72_1H"] = df["Close"].rolling(window=72, min_periods=1).mean()

    if "Volume" in df.columns and df["Volume"].sum() > 0:
        df["Activity"] = df["Volume"].astype(float)
    else:
        df["Activity"] = (df["High"] - df["Low"]) * pip_mult

    tr = np.maximum(
        df["High"] - df["Low"],
        np.maximum(
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ),
    )
    df["ATR24_Pips"] = (tr.rolling(24, min_periods=1).mean() * pip_mult).clip(lower=1.0)
    df["Range_Pips"] = (df["High"] - df["Low"]) * pip_mult

    jst_index = df.index + pd.Timedelta(hours=jst_offset_hours)
    df["JST_Time"] = jst_index
    df["JST_Hour"] = jst_index.hour
    df["Is_Tokyo_Session"] = ((df["JST_Hour"] >= 8) & (df["JST_Hour"] < 17)).astype(np.float32)

    df["Session_Med_Range"] = (
        df.groupby("JST_Hour")["Range_Pips"]
        .transform(lambda s: s.shift(1).rolling(20, min_periods=3).median())
        .fillna(df["ATR24_Pips"])
        .clip(lower=1.0)
    )
    df["Session_Rel_Vol"] = (df["Range_Pips"] / df["Session_Med_Range"]).clip(0.0, 4.0) / 2.0 - 0.5

    df["MA72_Slope_Pips"] = (df["MA72_1H"] - df["MA72_1H"].shift(8)).fillna(0.0) * pip_mult
    df["MA72_Slope_ATR"] = (df["MA72_Slope_Pips"] / df["ATR24_Pips"]).clip(-3.0, 3.0) / 3.0
    df["Dist_MA72_ATR"] = (((df["Close"] - df["MA72_1H"]) * pip_mult) / df["ATR24_Pips"]).clip(-4.0, 4.0) / 4.0

    df["Low_120H"] = df["Low"].rolling(120, min_periods=24).min().shift(1).fillna(df["Low"])
    df["High_120H"] = df["High"].rolling(120, min_periods=24).max().shift(1).fillna(df["High"])
    span_120 = (df["High_120H"] - df["Low_120H"]).clip(lower=1e-6)
    df["Donchian_5D_Pos"] = ((df["Close"] - df["Low_120H"]) / span_120).clip(0.0, 1.0) - 0.5

    df["Ret_8H_Pips"] = (df["Close"] - df["Close"].shift(8)).fillna(0.0) * pip_mult
    df["Ret_8H_ATR"] = (df["Ret_8H_Pips"] / df["ATR24_Pips"]).clip(-4.0, 4.0) / 4.0

    cross_08_list, cross_17_list = [], []
    for dt in df.index:
        c08, c17 = will_cross_jst_boundaries(dt, horizon_hours=horizon, jst_offset_hours=jst_offset_hours)
        cross_08_list.append(1.0 if c08 else 0.0)
        cross_17_list.append(1.0 if c17 else 0.0)
    df["Will_Cross_JST08"] = np.array(cross_08_list, dtype=np.float32)
    df["Will_Cross_JST17"] = np.array(cross_17_list, dtype=np.float32)
    df["Is_Cross_Fault"] = (df["Will_Cross_JST08"] > 0.5) | (df["Will_Cross_JST17"] > 0.5)
    return df


def build_causal_4h_series(
    df_1h: pd.DataFrame,
    ma_window_4h: int = 18,
    anchor_offset_hours: int = 3,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """按 JST 交接边界对齐的 4H 锚点无未来泄露合成器（使用 Timedelta 整除兼容 Pandas 3.x）"""
    epoch = pd.Timestamp("1970-01-01")
    shifted_td = (df_1h.index - pd.Timedelta(hours=anchor_offset_hours)) - epoch
    bucket_ids = (shifted_td // pd.Timedelta(hours=4)).to_numpy(dtype=np.int64)

    unique_buckets, bar_idx_in_4h = np.unique(bucket_ids, return_inverse=True)
    n_4h = len(unique_buckets)

    o_4h = np.zeros(n_4h, dtype=np.float64)
    h_4h = np.zeros(n_4h, dtype=np.float64)
    l_4h = np.zeros(n_4h, dtype=np.float64)
    c_4h = np.zeros(n_4h, dtype=np.float64)
    act_4h = np.zeros(n_4h, dtype=np.float64)
    hr_4h = np.zeros(n_4h, dtype=np.float64)
    counts = np.zeros(n_4h, dtype=np.int32)
    end_times = [None] * n_4h

    opens_1h = df_1h["Open"].values
    highs_1h = df_1h["High"].values
    lows_1h = df_1h["Low"].values
    closes_1h = df_1h["Close"].values
    acts_1h = df_1h["Activity"].values
    hours_1h = df_1h.index.hour.values + df_1h.index.minute.values / 60.0
    times_1h = df_1h.index

    for i in range(len(df_1h)):
        b = bar_idx_in_4h[i]
        if counts[b] == 0:
            o_4h[b] = opens_1h[i]
            h_4h[b] = highs_1h[i]
            l_4h[b] = lows_1h[i]
            hr_4h[b] = hours_1h[i]
        else:
            if highs_1h[i] > h_4h[b]:
                h_4h[b] = highs_1h[i]
            if lows_1h[i] < l_4h[b]:
                l_4h[b] = lows_1h[i]
        c_4h[b] = closes_1h[i]
        act_4h[b] += acts_1h[i]
        counts[b] += 1
        end_times[b] = times_1h[i]

    df_4h = pd.DataFrame(
        {
            "Open": o_4h,
            "High": h_4h,
            "Low": l_4h,
            "Close": c_4h,
            "Activity": act_4h,
            "Hour": hr_4h,
            "Bar_Count": counts,
        },
        index=pd.DatetimeIndex(end_times, name="Datetime"),
    )

    fast_4h = max(3, ma_window_4h // 3)
    mid_4h = ma_window_4h
    slow_4h = ma_window_4h * 2
    df_4h["MA_Fast"] = df_4h["Close"].rolling(window=fast_4h, min_periods=1).mean()
    df_4h["MA_Mid"] = df_4h["Close"].rolling(window=mid_4h, min_periods=1).mean()
    df_4h["MA_Slow"] = df_4h["Close"].rolling(window=slow_4h, min_periods=1).mean()

    return df_4h, bar_idx_in_4h, counts


# ==============================================================================
# 4A. 历史纯样本外双流推理特征构建器
# ==============================================================================
def build_dual_inference_dataset(
    df: pd.DataFrame,
    infer_start: str,
    window_size_1h: int = 72,
    window_size_4h: int = 72,
    ma_window_1h: int = 24,
    ma_window_4h: int = 18,
    horizon: int = 8,
    anchor_offset_hours: int = 3,
    jst_offset_hours: int = 9,
    pip_mult: float = 100.0,
    img_height: int = 128,
    warmup_bars: int = 600,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    infer_ts = pd.Timestamp(infer_start)

    pos_after = int(df.index.searchsorted(infer_ts, side="left"))
    if pos_after >= len(df):
        raise ValueError(f"数据中不存在 {infer_ts} 及之后的K线，当前数据最晚时间为 {df.index.max()}")

    min_req_1h = max(warmup_bars, window_size_4h * 4 + 120)
    slice_start = max(0, pos_after - min_req_1h)
    raw_slice = df.iloc[slice_start:].copy()

    if len(raw_slice) < window_size_1h:
        raise ValueError(f"包含预热期在内总K线仅 {len(raw_slice)} 根，不足以构建推理窗口。")

    data = prepare_1h_context_features(
        raw_slice,
        ma_window_1h=ma_window_1h,
        pip_mult=pip_mult,
        jst_offset_hours=jst_offset_hours,
        horizon=horizon,
    )
    data["Exit_Time"] = data.index.to_series().shift(-horizon)
    data["Exit_Price"] = data["Close"].shift(-horizon)

    df_4h, bar_idx_in_4h, _ = build_causal_4h_series(
        data,
        ma_window_4h=ma_window_4h,
        anchor_offset_hours=anchor_offset_hours,
    )

    ohlc_1h = data[["Open", "High", "Low", "Close"]].values
    ma_f1, ma_m1, ma_s1 = data["MA_Fast"].values, data["MA_Mid"].values, data["MA_Slow"].values
    act_1h = data["Activity"].values
    hrs_1h = data.index.hour.values + data.index.minute.values / 60.0
    jst_hrs_1h = data["JST_Hour"].values
    times_1h = data.index

    ohlc_4h = df_4h[["Open", "High", "Low", "Close"]].values
    ma_f4, ma_m4, ma_s4 = df_4h["MA_Fast"].values, df_4h["MA_Mid"].values, df_4h["MA_Slow"].values
    act_4h = df_4h["Activity"].values
    hrs_4h = df_4h["Hour"].values

    fast_4h = max(3, ma_window_4h // 3)
    mid_4h = ma_window_4h
    slow_4h = ma_window_4h * 2

    X_1h_list, X_4h_list, ctx_list, meta_rows = [], [], [], []

    for t in range(window_size_1h - 1, len(data)):
        curr_dt = times_1h[t]
        if curr_dt < infer_ts:
            continue

        b_idx = int(bar_idx_in_4h[t])
        if b_idx < window_size_4h - 1:
            continue

        # 1. 构建 1H 窗口（含 JST 断层线）
        s1 = t - window_size_1h + 1
        e1 = t + 1
        img_1h = render_precision_jbx_image(
            ohlc_window=ohlc_1h[s1:e1],
            ma_fast=ma_f1[s1:e1],
            ma_mid=ma_m1[s1:e1],
            ma_slow=ma_s1[s1:e1],
            act_window=act_1h[s1:e1],
            hours_window=hrs_1h[s1:e1],
            img_height=img_height,
            mark_session_faults=True,
            jst_hours_window=jst_hrs_1h[s1:e1],
        )

        # 2. 因果组装截止到 t 时刻的 4H 窗口（同步切片至 t + 1 避免布尔掩码长度越界）
        s4 = b_idx - window_size_4h + 1
        e4 = b_idx + 1
        w_ohlc_4h = ohlc_4h[s4:e4].copy()
        w_act_4h = act_4h[s4:e4].copy()
        w_hrs_4h = hrs_4h[s4:e4].copy()

        mask_curr_bucket = (bar_idx_in_4h[: t + 1] == b_idx)
        ohlc_curr_bucket = ohlc_1h[: t + 1][mask_curr_bucket]
        act_curr_bucket = act_1h[: t + 1][mask_curr_bucket]

        cur_o = float(ohlc_curr_bucket[0, 0])
        cur_h = float(np.max(ohlc_curr_bucket[:, 1]))
        cur_l = float(np.min(ohlc_curr_bucket[:, 2]))
        cur_c = float(ohlc_1h[t, 3])
        cur_act = float(np.sum(act_curr_bucket))
        cur_cnt = int(len(ohlc_curr_bucket))

        w_ohlc_4h[-1] = [cur_o, cur_h, cur_l, cur_c]
        w_act_4h[-1] = cur_act * (4.0 / max(cur_cnt, 1))

        closes_hist_4h = np.append(ohlc_4h[max(0, b_idx - slow_4h) : b_idx, 3], cur_c)
        w_maf4 = ma_f4[s4:e4].copy()
        w_mam4 = ma_m4[s4:e4].copy()
        w_mas4 = ma_s4[s4:e4].copy()
        w_maf4[-1] = float(np.mean(closes_hist_4h[-fast_4h:]))
        w_mam4[-1] = float(np.mean(closes_hist_4h[-mid_4h:]))
        w_mas4[-1] = float(np.mean(closes_hist_4h[-slow_4h:]))

        img_4h = render_precision_jbx_image(
            ohlc_window=w_ohlc_4h,
            ma_fast=w_maf4,
            ma_mid=w_mam4,
            ma_slow=w_mas4,
            act_window=w_act_4h,
            hours_window=w_hrs_4h,
            img_height=img_height,
            mark_session_faults=False,
        )

        # 3. 9 维 JST / 波动率 / 趋势破位上下文向量
        row = data.iloc[t]
        bar_progress = (cur_cnt / 4.0) - 0.5
        ctx_vec = np.array(
            [
                bar_progress,
                float(row["Is_Tokyo_Session"]),
                float(row["Will_Cross_JST08"]),
                float(row["Will_Cross_JST17"]),
                float(row["Session_Rel_Vol"]),
                float(row["MA72_Slope_ATR"]),
                float(row["Dist_MA72_ATR"]),
                float(row["Donchian_5D_Pos"]),
                float(row["Ret_8H_ATR"]),
            ],
            dtype=np.float32,
        )

        veto_long, veto_short, veto_reason = check_regime_veto(
            close_p=float(row["Close"]),
            ma72=float(row["MA72_1H"]),
            slope_pips=float(row["MA72_Slope_Pips"]),
            low_120=float(row["Low_120H"]),
            high_120=float(row["High_120H"]),
            ret8h_pips=float(row["Ret_8H_Pips"]),
        )

        X_1h_list.append(img_1h)
        X_4h_list.append(img_4h)
        ctx_list.append(ctx_vec)
        meta_rows.append(
            {
                "Trigger_Time": curr_dt,
                "JST时间": row["JST_Time"].strftime("%Y-%m-%d %H:%M"),
                "跨JST断层": "是" if bool(row["Is_Cross_Fault"]) else "否",
                "Entry_Price": float(row["Close"]),
                "Exit_Time": row["Exit_Time"],
                "Exit_Price": float(row["Exit_Price"]) if pd.notna(row["Exit_Price"]) else np.nan,
                "Veto_Long": veto_long,
                "Veto_Short": veto_short,
                "熔断状态": veto_reason if veto_reason else "正常",
            }
        )

    if len(X_1h_list) == 0:
        raise ValueError(
            f"在 {infer_ts} 之后未生成任何双流推理样本（当前预热历史共 {pos_after} 根 1H K线，有效4H桶数={len(df_4h)}）。"
        )

    X_1h_arr = np.asarray(X_1h_list, dtype=np.float32)
    X_4h_arr = np.asarray(X_4h_list, dtype=np.float32)
    ctx_arr = np.asarray(ctx_list, dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)

    del data, df_4h, X_1h_list, X_4h_list, ctx_list
    gc.collect()
    return X_1h_arr, X_4h_arr, ctx_arr, meta_df


# ==============================================================================
# 4B. 下一小时“价格分支预测”双流张量生成器（CPU Speculative Branching）
# ==============================================================================
def build_next_hour_dual_branch_tensors(
    df: pd.DataFrame,
    window_size_1h: int = 72,
    window_size_4h: int = 72,
    ma_window_1h: int = 24,
    ma_window_4h: int = 18,
    horizon: int = 8,
    anchor_offset_hours: int = 3,
    jst_offset_hours: int = 9,
    pip_mult: float = 100.0,
    img_height: int = 128,
    pip_unit: float = 0.01,
    pip_min: int = -60,
    pip_max: int = 60,
    pip_step: int = 2,
    next_bar_time: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.Timestamp, float]:
    """
    基于最新已完成K线，构造未来1小时不同收盘价位（pip_min ~ pip_max）的假设K线，
    同步更新 1H 窗口（含 JST 断层）、因果 4H 窗口（含跨锚点判断）以及 9 维上下文向量。
    """
    need_hist = max(window_size_4h * 4 + 160, 600)
    if len(df) < window_size_4h * 4:
        raise ValueError(f"历史 1H K线不足 {window_size_4h * 4} 根，无法构建双流下一小时分支窗口。")

    raw_tail = df.iloc[-need_hist:].copy()
    data = prepare_1h_context_features(
        raw_tail,
        ma_window_1h=ma_window_1h,
        pip_mult=pip_mult,
        jst_offset_hours=jst_offset_hours,
        horizon=horizon,
    )
    df_4h, bar_idx_in_4h, _ = build_causal_4h_series(
        data,
        ma_window_4h=ma_window_4h,
        anchor_offset_hours=anchor_offset_hours,
    )

    last_dt = pd.Timestamp(data.index[-1])
    last_close = float(data["Close"].iloc[-1])
    next_dt = pd.Timestamp(next_bar_time) if next_bar_time else (last_dt + pd.Timedelta(hours=1))
    next_hour_val = float(next_dt.hour + next_dt.minute / 60.0)
    next_jst_dt = next_dt + pd.Timedelta(hours=jst_offset_hours)
    next_jst_hour = int(next_jst_dt.hour)
    next_is_tokyo = 1.0 if (8 <= next_jst_hour < 17) else 0.0
    c08_next, c17_next = will_cross_jst_boundaries(next_dt, horizon_hours=horizon, jst_offset_hours=jst_offset_hours)
    is_cross_fault_next = c08_next or c17_next

    # 1H 历史窗口（前 71 根）
    hist_len_1h = window_size_1h - 1
    ohlc_hist_1h = data[["Open", "High", "Low", "Close"]].values[-hist_len_1h:]
    maf_hist_1h = data["MA_Fast"].values[-hist_len_1h:]
    mam_hist_1h = data["MA_Mid"].values[-hist_len_1h:]
    mas_hist_1h = data["MA_Slow"].values[-hist_len_1h:]
    act_hist_1h = data["Activity"].values[-hist_len_1h:]
    hrs_hist_1h = (data.index.hour.values + data.index.minute.values / 60.0)[-hist_len_1h:]
    jst_hrs_hist_1h = data["JST_Hour"].values[-hist_len_1h:]

    closes_recent_1h = data["Close"].values
    highs_recent_1h = data["High"].values
    lows_recent_1h = data["Low"].values
    fast_1h = max(4, ma_window_1h // 3)
    mid_1h = ma_window_1h
    slow_1h = ma_window_1h * 2

    has_real_vol = "Volume" in data.columns and data["Volume"].sum() > 0
    median_vol_1h = float(np.median(act_hist_1h[-24:])) if len(act_hist_1h) > 0 else 1.0

    # 同 JST 时段历史波幅中位数（用于 next_dt 的 Session_Rel_Vol）
    same_hr_hist = data[data["JST_Hour"] == next_jst_hour]["Range_Pips"]
    sess_med_range = float(same_hr_hist.tail(20).median()) if len(same_hr_hist) >= 3 else float(data["ATR24_Pips"].iloc[-1])
    sess_med_range = max(sess_med_range, 1.0)

    # 5 日 Donchian 通道基准（最新 120 根已完成 1H K线）
    low_120_base = float(data["Low"].iloc[-120:].min())
    high_120_base = float(data["High"].iloc[-120:].max())
    span_120_base = max(high_120_base - low_120_base, 1e-6)
    ma72_7bars_ago = float(data["MA72_1H"].iloc[-8]) if len(data) >= 8 else float(data["MA72_1H"].iloc[-1])
    close_7bars_ago = float(data["Close"].iloc[-8]) if len(data) >= 8 else last_close

    # 判断 next_dt 属于当前 4H 桶还是开启新 4H 桶（兼容 Pandas 3.x 时间戳精度）
    epoch = pd.Timestamp("1970-01-01")
    b_last = int(((last_dt - pd.Timedelta(hours=anchor_offset_hours)) - epoch) // pd.Timedelta(hours=4))
    b_next = int(((next_dt - pd.Timedelta(hours=anchor_offset_hours)) - epoch) // pd.Timedelta(hours=4))
    same_4h_bucket = (b_last == b_next)

    fast_4h = max(3, ma_window_4h // 3)
    mid_4h = ma_window_4h
    slow_4h = ma_window_4h * 2

    ohlc_4h_all = df_4h[["Open", "High", "Low", "Close"]].values
    maf_4h_all = df_4h["MA_Fast"].values
    mam_4h_all = df_4h["MA_Mid"].values
    mas_4h_all = df_4h["MA_Slow"].values
    act_4h_all = df_4h["Activity"].values
    hrs_4h_all = df_4h["Hour"].values
    cnt_4h_all = df_4h["Bar_Count"].values

    if same_4h_bucket:
        # 仍在当前未走完的第 72 根 4H 桶内
        base_ohlc_4h = ohlc_4h_all[-window_size_4h:].copy()
        base_maf_4h = maf_4h_all[-window_size_4h:].copy()
        base_mam_4h = mam_4h_all[-window_size_4h:].copy()
        base_mas_4h = mas_4h_all[-window_size_4h:].copy()
        base_act_4h = act_4h_all[-window_size_4h:].copy()
        base_hrs_4h = hrs_4h_all[-window_size_4h:].copy()
        cur_4h_o, cur_4h_h, cur_4h_l, _ = base_ohlc_4h[-1]
        cur_4h_act_prev = float(base_act_4h[-1])
        cur_4h_cnt_new = int(cnt_4h_all[-1]) + 1
        hist_4h_closes_before_last = ohlc_4h_all[-(slow_4h + 1) : -1, 3]
    else:
        # 跨越 4H 边界，截取前 71 根 4H 桶，第 72 根由 next_dt 新开启
        hist_len_4h = window_size_4h - 1
        base_ohlc_4h = np.vstack([ohlc_4h_all[-hist_len_4h:], [[last_close, last_close, last_close, last_close]]])
        base_maf_4h = np.append(maf_4h_all[-hist_len_4h:], last_close)
        base_mam_4h = np.append(mam_4h_all[-hist_len_4h:], last_close)
        base_mas_4h = np.append(mas_4h_all[-hist_len_4h:], last_close)
        base_act_4h = np.append(act_4h_all[-hist_len_4h:], median_vol_1h * 4.0)
        base_hrs_4h = np.append(hrs_4h_all[-hist_len_4h:], next_hour_val)
        cur_4h_o = last_close
        cur_4h_h = last_close
        cur_4h_l = last_close
        cur_4h_act_prev = 0.0
        cur_4h_cnt_new = 1
        hist_4h_closes_before_last = ohlc_4h_all[-slow_4h:, 3]

    pip_offsets = np.arange(pip_min, pip_max + pip_step, pip_step, dtype=int)
    X_1h_branches, X_4h_branches, ctx_branches, branch_rows = [], [], [], []

    for offset in pip_offsets:
        cand_close = round(last_close + float(offset) * pip_unit, 5)
        cand_open = last_close
        cand_high = max(cand_open, cand_close)
        cand_low = min(cand_open, cand_close)

        # 1. 更新 1H 72根窗口
        ma_f1_next = float(np.mean(np.append(closes_recent_1h[-(fast_1h - 1):], cand_close)))
        ma_m1_next = float(np.mean(np.append(closes_recent_1h[-(mid_1h - 1):], cand_close)))
        ma_s1_next = float(np.mean(np.append(closes_recent_1h[-(slow_1h - 1):], cand_close)))
        act_1h_next = median_vol_1h if has_real_vol else max(cand_high - cand_low, pip_unit) * pip_mult

        ohlc_72_1h = np.vstack([ohlc_hist_1h, [[cand_open, cand_high, cand_low, cand_close]]])
        maf_72_1h = np.append(maf_hist_1h, ma_f1_next)
        mam_72_1h = np.append(mam_hist_1h, ma_m1_next)
        mas_72_1h = np.append(mas_hist_1h, ma_s1_next)
        act_72_1h = np.append(act_hist_1h, act_1h_next)
        hrs_72_1h = np.append(hrs_hist_1h, next_hour_val)
        jst_72_1h = np.append(jst_hrs_hist_1h, next_jst_hour)

        img_1h = render_precision_jbx_image(
            ohlc_window=ohlc_72_1h,
            ma_fast=maf_72_1h,
            ma_mid=mam_72_1h,
            ma_slow=mas_72_1h,
            act_window=act_72_1h,
            hours_window=hrs_72_1h,
            img_height=img_height,
            mark_session_faults=True,
            jst_hours_window=jst_72_1h,
        )

        # 2. 更新 4H 72根窗口
        w_ohlc_4h = base_ohlc_4h.copy()
        w_maf_4h = base_maf_4h.copy()
        w_mam_4h = base_mam_4h.copy()
        w_mas_4h = base_mas_4h.copy()
        w_act_4h = base_act_4h.copy()

        new_4h_h = max(cur_4h_h, cand_high)
        new_4h_l = min(cur_4h_l, cand_low)
        w_ohlc_4h[-1] = [cur_4h_o, new_4h_h, new_4h_l, cand_close]
        w_act_4h[-1] = (cur_4h_act_prev + act_1h_next) * (4.0 / max(cur_4h_cnt_new, 1))

        closes_4h_seq = np.append(hist_4h_closes_before_last, cand_close)
        w_maf_4h[-1] = float(np.mean(closes_4h_seq[-fast_4h:]))
        w_mam_4h[-1] = float(np.mean(closes_4h_seq[-mid_4h:]))
        w_mas_4h[-1] = float(np.mean(closes_4h_seq[-slow_4h:]))

        img_4h = render_precision_jbx_image(
            ohlc_window=w_ohlc_4h,
            ma_fast=w_maf_4h,
            ma_mid=w_mam_4h,
            ma_slow=w_mas_4h,
            act_window=w_act_4h,
            hours_window=base_hrs_4h,
            img_height=img_height,
            mark_session_faults=False,
        )

        # 3. 更新 9 维上下文特征与趋势破位风控判定
        h_seq_24 = np.append(highs_recent_1h[-23:], cand_high)
        l_seq_24 = np.append(lows_recent_1h[-23:], cand_low)
        c_prev_24 = closes_recent_1h[-24:]
        tr_24 = np.maximum(h_seq_24 - l_seq_24, np.maximum(np.abs(h_seq_24 - c_prev_24), np.abs(l_seq_24 - c_prev_24)))
        atr24_next = max(float(np.mean(tr_24) * pip_mult), 1.0)

        range_next_pips = (cand_high - cand_low) * pip_mult
        sess_rel_vol_next = float(np.clip(range_next_pips / sess_med_range, 0.0, 4.0) / 2.0 - 0.5)

        ma72_next = float(np.mean(np.append(closes_recent_1h[-71:], cand_close)))
        slope_next_pips = (ma72_next - ma72_7bars_ago) * pip_mult
        slope_atr_next = float(np.clip(slope_next_pips / atr24_next, -3.0, 3.0) / 3.0)
        dist_atr_next = float(np.clip(((cand_close - ma72_next) * pip_mult) / atr24_next, -4.0, 4.0) / 4.0)
        donchian_pos_next = float(np.clip((cand_close - low_120_base) / span_120_base, 0.0, 1.0) - 0.5)
        ret8h_next_pips = (cand_close - close_7bars_ago) * pip_mult
        ret8h_atr_next = float(np.clip(ret8h_next_pips / atr24_next, -4.0, 4.0) / 4.0)

        bar_progress = (cur_4h_cnt_new / 4.0) - 0.5
        ctx_vec = np.array(
            [
                bar_progress,
                next_is_tokyo,
                1.0 if c08_next else 0.0,
                1.0 if c17_next else 0.0,
                sess_rel_vol_next,
                slope_atr_next,
                dist_atr_next,
                donchian_pos_next,
                ret8h_atr_next,
            ],
            dtype=np.float32,
        )

        veto_long, veto_short, veto_reason = check_regime_veto(
            close_p=cand_close,
            ma72=ma72_next,
            slope_pips=slope_next_pips,
            low_120=low_120_base,
            high_120=high_120_base,
            ret8h_pips=ret8h_next_pips,
        )

        X_1h_branches.append(img_1h)
        X_4h_branches.append(img_4h)
        ctx_branches.append(ctx_vec)
        branch_rows.append(
            {
                "目标预测时间": next_dt,
                "目标JST时间": next_jst_dt.strftime("%Y-%m-%d %H:%M"),
                "跨JST断层": "是" if is_cross_fault_next else "否",
                "基准现价": round(last_close, 5),
                "偏移(pips)": int(offset),
                "假定下小时收盘价": round(cand_close, 5),
                "涨跌幅(%)": round((cand_close / last_close - 1.0) * 100.0, 4),
                "Veto_Long": veto_long,
                "Veto_Short": veto_short,
                "熔断状态": veto_reason if veto_reason else "正常",
            }
        )

    return (
        np.asarray(X_1h_branches, dtype=np.float32),
        np.asarray(X_4h_branches, dtype=np.float32),
        np.asarray(ctx_branches, dtype=np.float32),
        pd.DataFrame(branch_rows),
        last_dt,
        last_close,
    )


# ==============================================================================
# 5. 双流时空融合网络结构定义（与训练代码完全一致）
# ==============================================================================
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, pool_size: tuple[int, int]):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=(5, 3), padding=(2, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=1, bias=False), nn.BatchNorm2d(out_c))
            if in_c != out_c
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(kernel_size=pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        out = self.act(h + self.shortcut(x))
        return self.pool(out)


class DualStreamJBXResNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        channels_1h: tuple[int, ...] = (20, 40, 80, 112),
        channels_4h: tuple[int, ...] = (12, 24, 48, 64),
        feat_dim_1h: int = 96,
        feat_dim_4h: int = 48,
        ctx_dim: int = 9,
        dropout_p: float = 0.30,
    ):
        super().__init__()
        c1 = list(channels_1h)
        c4 = list(channels_4h)

        self.stage1_1h = ResConvBlock(in_channels, c1[0], pool_size=(2, 1))
        self.stage2_1h = ResConvBlock(c1[0], c1[1], pool_size=(2, 2))
        self.stage3_1h = ResConvBlock(c1[1], c1[2], pool_size=(2, 2))
        self.stage4_1h = ResConvBlock(c1[2], c1[3], pool_size=(2, 2))

        self.global_pool_1h = nn.AdaptiveAvgPool2d((2, 6))
        self.recent_pool_1h = nn.AdaptiveAvgPool2d((2, 2))
        in_linear_1h = c1[3] * (2 * 6 + 2 * 2)
        self.feature_proj_1h = nn.Sequential(
            nn.Dropout(p=0.15),
            nn.Linear(in_linear_1h, feat_dim_1h),
            nn.LayerNorm(feat_dim_1h),
            nn.SiLU(inplace=True),
        )

        self.stage1_4h = ResConvBlock(in_channels, c4[0], pool_size=(2, 1))
        self.stage2_4h = ResConvBlock(c4[0], c4[1], pool_size=(2, 2))
        self.stage3_4h = ResConvBlock(c4[1], c4[2], pool_size=(2, 2))
        self.stage4_4h = ResConvBlock(c4[2], c4[3], pool_size=(2, 2))

        self.global_pool_4h = nn.AdaptiveAvgPool2d((2, 6))
        self.recent_pool_4h = nn.AdaptiveAvgPool2d((2, 2))
        in_linear_4h = c4[3] * (2 * 6 + 2 * 2)
        self.feature_proj_4h = nn.Sequential(
            nn.Dropout(p=0.15),
            nn.Linear(in_linear_4h, feat_dim_4h),
            nn.LayerNorm(feat_dim_4h),
            nn.SiLU(inplace=True),
        )

        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
        )

        self.film_generator = nn.Sequential(
            nn.Linear(feat_dim_4h + 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, feat_dim_1h * 2),
        )

        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(feat_dim_1h, 1)

    def extract_features(self, x_1h: torch.Tensor, x_4h: torch.Tensor, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self.stage4_1h(self.stage3_1h(self.stage2_1h(self.stage1_1h(x_1h))))
        g1 = self.global_pool_1h(f1).flatten(1)
        r1 = self.recent_pool_1h(f1[:, :, :, -min(2, f1.shape[-1]):]).flatten(1)
        z_1h = self.feature_proj_1h(torch.cat([g1, r1], dim=1))

        f4 = self.stage4_4h(self.stage3_4h(self.stage2_4h(self.stage1_4h(x_4h))))
        g4 = self.global_pool_4h(f4).flatten(1)
        r4 = self.recent_pool_4h(f4[:, :, :, -min(2, f4.shape[-1]):]).flatten(1)
        z_4h = self.feature_proj_4h(torch.cat([g4, r4], dim=1))

        z_ctx = self.ctx_net(ctx)
        film_params = self.film_generator(torch.cat([z_4h, z_ctx], dim=1))
        gamma_raw, beta = torch.chunk(film_params, 2, dim=1)
        gamma = 1.0 + 0.5 * torch.tanh(gamma_raw)

        z_mod = gamma * z_1h + beta
        return z_mod, gamma

    def forward(self, x_1h: torch.Tensor, x_4h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        z_mod, _ = self.extract_features(x_1h, x_4h, ctx)
        return self.classifier(self.dropout(z_mod)).squeeze(-1)


# ==============================================================================
# 6. 只读加载与纯 CPU 双流集成前向推理（不含任何训练或 .pt 写入操作）
# ==============================================================================
def calc_file_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_dual_models_readonly(weight_path: Path) -> tuple[list[DualStreamJBXResNet], dict, str]:
    if not weight_path.exists():
        raise FileNotFoundError(f"找不到权重文件: {weight_path}")

    hash_before = calc_file_sha256(weight_path)
    print(f"[安全校验] 加载前权重 SHA-256: {hash_before}", flush=True)

    with open(weight_path, "rb") as f:
        ckpt = torch.load(f, map_location=DEVICE, weights_only=False)

    config = ckpt.get("config", {})
    state_dicts = ckpt["state_dicts"]
    in_channels = int(config.get("in_channels", 3))
    channels_1h = tuple(config.get("channels_1h", (20, 40, 80, 112)))
    channels_4h = tuple(config.get("channels_4h", (12, 24, 48, 64)))
    feat_dim_1h = int(config.get("feat_dim_1h", 96))
    feat_dim_4h = int(config.get("feat_dim_4h", 48))
    ctx_dim = int(config.get("ctx_dim", 9))

    models: list[DualStreamJBXResNet] = []
    for sd in state_dicts:
        model = DualStreamJBXResNet(
            in_channels=in_channels,
            channels_1h=channels_1h,
            channels_4h=channels_4h,
            feat_dim_1h=feat_dim_1h,
            feat_dim_4h=feat_dim_4h,
            ctx_dim=ctx_dim,
            dropout_p=0.30,
        ).to(DEVICE)
        model.load_state_dict(sd, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        models.append(model)

    print(
        f"[权重就绪] 成功只读加载 {len(models)} 个 1H+4H 双流集成模型 | "
        f"训练截止日: {config.get('train_end', '未知')}",
        flush=True,
    )
    return models, config, hash_before


@torch.inference_mode()
def predict_dual_ensemble(
    models: list[DualStreamJBXResNet],
    X_1h: np.ndarray,
    X_4h: np.ndarray,
    ctx: np.ndarray,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = TensorDataset(
        torch.from_numpy(X_1h),
        torch.from_numpy(X_4h),
        torch.from_numpy(ctx),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    prob_batches = []
    for x1_b, x4_b, ctx_b in loader:
        x1_b = x1_b.to(DEVICE)
        x4_b = x4_b.to(DEVICE)
        ctx_b = ctx_b.to(DEVICE)
        batch_mat = np.column_stack(
            [torch.sigmoid(m(x1_b, x4_b, ctx_b)).cpu().numpy().astype(np.float64) for m in models]
        )
        prob_batches.append(batch_mat)

    prob_matrix = np.concatenate(prob_batches, axis=0)
    mean_prob = prob_matrix.mean(axis=1)
    return mean_prob, prob_matrix


def evaluate_execution_signal(
    prob: float,
    is_cross_fault: bool,
    veto_long: bool,
    veto_short: bool,
    bull_th: float,
    bear_th: float,
    neutral_line: float,
    cross_penalty: float,
    enable_regime_veto: bool,
) -> tuple[str, str, str]:
    """返回: (原始模型方向, 叠加JST与熔断后的执行方向, 拦截或放行说明)"""
    eff_bull = min(0.95, bull_th + (cross_penalty if is_cross_fault else 0.0))
    eff_bear = max(0.05, bear_th - (cross_penalty if is_cross_fault else 0.0))

    raw_dir = "空仓观望"
    if prob >= bull_th and prob > neutral_line:
        raw_dir = "看多(LONG)"
    elif prob <= bear_th and prob < neutral_line:
        raw_dir = "看空(SHORT)"

    if prob >= eff_bull and prob > neutral_line:
        if enable_regime_veto and veto_long:
            return raw_dir, "空仓观望", f"触发趋势破位禁多熔断 (要求>={eff_bull:.2f})"
        return raw_dir, "看多(LONG)", f"放行 (门槛>={eff_bull:.2f})"

    if prob <= eff_bear and prob < neutral_line:
        if enable_regime_veto and veto_short:
            return raw_dir, "空仓观望", f"触发趋势破位禁空熔断 (要求<={eff_bear:.2f})"
        return raw_dir, "看空(SHORT)", f"放行 (门槛<={eff_bear:.2f})"

    if raw_dir != "空仓观望" and is_cross_fault:
        return raw_dir, "空仓观望", f"跨JST断层提高门槛至 {eff_bull:.2f}/{eff_bear:.2f} 过滤"

    return raw_dir, "空仓观望", "-"


# ==============================================================================
# 7. 主执行流程（模块1: 历史样本外验证 + 模块2: 下一小时价格分支预测）
# ==============================================================================
def main() -> None:
    models, config, hash_before = load_dual_models_readonly(WEIGHT_PATH)

    window_size_1h = int(config.get("window_size_1h", 72))
    window_size_4h = int(config.get("window_size_4h", 72))
    ma_window_1h = int(config.get("ma_window_1h", 24))
    ma_window_4h = int(config.get("ma_window_4h", 18))
    horizon = int(config.get("horizon", 8))
    anchor_offset_hours = int(config.get("anchor_offset_hours", 3))
    jst_offset_hours = int(config.get("jst_offset_hours", 9))
    pip_mult = float(config.get("pip_multiplier", 100.0))
    img_height = int(config.get("img_height", 128))

    bull_th = float(config.get("bull_prob_th", 0.80))
    bear_th = float(config.get("bear_prob_th", 0.20))
    neutral_line = float(config.get("neutral_line", 0.50))
    cross_penalty = float(config.get("cross_boundary_penalty", 0.08))
    enable_regime_veto = bool(config.get("enable_regime_veto", True))
    max_concurrent = int(config.get("max_concurrent_positions", 2))

    raw_df = load_hourly_fx_data(MARKET_DATA_PATH)
    print(f"[数据加载] 原始行情范围: {raw_df.index.min()} 至 {raw_df.index.max()} | 共 {len(raw_df)} 根有效K线", flush=True)

    # --------------------------------------------------------------------------
    # 模块 1：2026-12-01 以来历史纯样本外逐小时推理
    # --------------------------------------------------------------------------
    X_1h_inf, X_4h_inf, ctx_inf, meta_df = build_dual_inference_dataset(
        df=raw_df,
        infer_start=INFER_START,
        window_size_1h=window_size_1h,
        window_size_4h=window_size_4h,
        ma_window_1h=ma_window_1h,
        ma_window_4h=ma_window_4h,
        horizon=horizon,
        anchor_offset_hours=anchor_offset_hours,
        jst_offset_hours=jst_offset_hours,
        pip_mult=pip_mult,
        img_height=img_height,
        warmup_bars=WARMUP_BARS,
    )
    print(
        f"[张量就绪] 1H推理张量: {X_1h_inf.shape} | 4H推理张量: {X_4h_inf.shape} | "
        f"时段: {meta_df['Trigger_Time'].min()} 至 {meta_df['Trigger_Time'].max()}",
        flush=True,
    )

    mean_prob, prob_matrix = predict_dual_ensemble(models, X_1h_inf, X_4h_inf, ctx_inf, batch_size=BATCH_SIZE)

    meta_df["上涨概率"] = np.round(mean_prob, 4)
    meta_df["下跌概率"] = np.round(1.0 - mean_prob, 4)
    meta_df["模型最低概率"] = np.round(prob_matrix.min(axis=1), 4)
    meta_df["模型最高概率"] = np.round(prob_matrix.max(axis=1), 4)
    meta_df["模型极差"] = np.round(prob_matrix.max(axis=1) - prob_matrix.min(axis=1), 4)

    raw_dirs, exec_dirs, gate_notes = [], [], []
    active_exits: list[pd.Timestamp] = []

    for i, row in meta_df.iterrows():
        curr_t = pd.Timestamp(row["Trigger_Time"])
        active_exits = [et for et in active_exits if et > curr_t]

        r_dir, e_dir, note = evaluate_execution_signal(
            prob=float(mean_prob[i]),
            is_cross_fault=(row["跨JST断层"] == "是"),
            veto_long=bool(row["Veto_Long"]),
            veto_short=bool(row["Veto_Short"]),
            bull_th=bull_th,
            bear_th=bear_th,
            neutral_line=neutral_line,
            cross_penalty=cross_penalty,
            enable_regime_veto=enable_regime_veto,
        )

        if e_dir != "空仓观望":
            if len(active_exits) >= max_concurrent:
                e_dir = "空仓观望"
                note = f"并发持仓已满({max_concurrent}笔)跳过"
            else:
                exit_t = pd.Timestamp(row["Exit_Time"]) if pd.notna(row["Exit_Time"]) else (curr_t + pd.Timedelta(hours=horizon))
                active_exits.append(exit_t)

        raw_dirs.append(r_dir)
        exec_dirs.append(e_dir)
        gate_notes.append(note)

    meta_df["原始模型方向"] = raw_dirs
    meta_df["方向"] = exec_dirs
    meta_df["风控与断层判定"] = gate_notes

    dir_sign = np.where(meta_df["方向"] == "看多(LONG)", 1.0, np.where(meta_df["方向"] == "看空(SHORT)", -1.0, 0.0))
    gross_pips = ((meta_df["Exit_Price"] - meta_df["Entry_Price"]) / PIP_UNIT) * dir_sign
    meta_df["事后净收益(pips)"] = np.where(
        (dir_sign != 0.0) & meta_df["Exit_Price"].notna(),
        np.round(gross_pips - SPREAD_PIPS, 2),
        np.nan,
    )

    print("\n" + "=" * 128)
    print(
        f"【一、{INFER_START} 起 1H+4H 双流纯样本外推理结果】 "
        f"常规门槛 >= {bull_th:.2f}/<= {bear_th:.2f} | 跨JST断层门槛 >= {bull_th+cross_penalty:.2f}/<= {bear_th-cross_penalty:.2f}"
    )
    print("=" * 128)
    for _, row in meta_df.iterrows():
        t_str = f"{row['Trigger_Time']} (JST {row['JST时间'][-5:]}|断层:{row['跨JST断层']})"
        p_str = f"涨={row['上涨概率']:.4f} ({row['模型最低概率']:.4f}~{row['模型最高概率']:.4f})"
        sig_str = row["方向"]
        if sig_str == "空仓观望":
            pnl_str = row["风控与断层判定"]
        elif pd.notna(row["事后净收益(pips)"]):
            pnl_str = f"已平仓净收益: {row['事后净收益(pips)']:+.2f} pips"
        else:
            pnl_str = "【最新未满8H，持仓观察】"
        print(f"{t_str:<36} | 现价={row['Entry_Price']:.3f} | {p_str} | {sig_str:<10} | {pnl_str}")

    triggered = meta_df[meta_df["方向"] != "空仓观望"]
    closed_trades = triggered.dropna(subset=["事后净收益(pips)"])
    win_rate_str = f"{(closed_trades['事后净收益(pips)'] > 0).mean():.2%}" if len(closed_trades) > 0 else "N/A"
    print("\n" + "-" * 128)
    print(
        f"[历史推理汇总] 共评估 {len(meta_df)} 根小时K线 | 放行信号={len(triggered)} 笔 | "
        f"已满8H平仓={len(closed_trades)} 笔 | 胜率={win_rate_str} | "
        f"累计净收益={closed_trades['事后净收益(pips)'].sum():+.2f} pips"
    )
    saved_hist = safe_to_csv(meta_df.drop(columns=["Veto_Long", "Veto_Short"]), HIST_OUTPUT_CSV)

    # --------------------------------------------------------------------------
    # 模块 2：下一小时“价格分支预测”（CPU Speculative Branching）
    # --------------------------------------------------------------------------
    X_1h_br, X_4h_br, ctx_br, branch_df, last_dt, last_close = build_next_hour_dual_branch_tensors(
        df=raw_df,
        window_size_1h=window_size_1h,
        window_size_4h=window_size_4h,
        ma_window_1h=ma_window_1h,
        ma_window_4h=ma_window_4h,
        horizon=horizon,
        anchor_offset_hours=anchor_offset_hours,
        jst_offset_hours=jst_offset_hours,
        pip_mult=pip_mult,
        img_height=img_height,
        pip_unit=PIP_UNIT,
        pip_min=BRANCH_PIP_MIN,
        pip_max=BRANCH_PIP_MAX,
        pip_step=BRANCH_PIP_STEP,
        next_bar_time=NEXT_BAR_TIME,
    )
    b_mean_prob, b_prob_mat = predict_dual_ensemble(models, X_1h_br, X_4h_br, ctx_br, batch_size=BATCH_SIZE)

    branch_df["上涨概率(做多)"] = np.round(b_mean_prob, 4)
    branch_df["下跌概率(做空)"] = np.round(1.0 - b_mean_prob, 4)
    branch_df["模型最低"] = np.round(b_prob_mat.min(axis=1), 4)
    branch_df["模型最高"] = np.round(b_prob_mat.max(axis=1), 4)
    branch_df["模型极差"] = np.round(b_prob_mat.max(axis=1) - b_prob_mat.min(axis=1), 4)

    b_exec_cmds, b_notes = [], []
    for i, r in branch_df.iterrows():
        _, e_dir, note = evaluate_execution_signal(
            prob=float(b_mean_prob[i]),
            is_cross_fault=(r["跨JST断层"] == "是"),
            veto_long=bool(r["Veto_Long"]),
            veto_short=bool(r["Veto_Short"]),
            bull_th=bull_th,
            bear_th=bear_th,
            neutral_line=neutral_line,
            cross_penalty=cross_penalty,
            enable_regime_veto=enable_regime_veto,
        )
        if e_dir == "看多(LONG)":
            b_exec_cmds.append("【触发看多 LONG】")
        elif e_dir == "看空(SHORT)":
            b_exec_cmds.append("【触发看空 SHORT】")
        else:
            b_exec_cmds.append("观望 (未达阈值或熔断)")
        b_notes.append(note)

    branch_df["分支触发指令"] = b_exec_cmds
    branch_df["风控判定说明"] = b_notes

    next_dt_str = str(branch_df["目标预测时间"].iloc[0])
    next_jst_str = str(branch_df["目标JST时间"].iloc[0])
    cross_tag = str(branch_df["跨JST断层"].iloc[0])
    print("\n" + "=" * 128)
    print(
        f"【二、下一小时双流价格分支预测】 基准K线: {last_dt} (收盘={last_close:.3f}) -> "
        f"目标K线: {next_dt_str} (JST {next_jst_str} | 跨JST断层={cross_tag})"
    )
    print("=" * 128)
    for _, r in branch_df.iterrows():
        offset_str = f"{r['偏移(pips)']:+4d} pips" if r["偏移(pips)"] != 0 else "   0 pips(平盘)"
        consensus_tag = " [高共识]" if ("触发" in r["分支触发指令"] and r["模型极差"] <= 0.15) else ""
        print(
            f"假定收盘={r['假定下小时收盘价']:.3f} ({offset_str} | {r['涨跌幅(%)']:+6.3f}%) | "
            f"涨={r['上涨概率(做多)']:.4f} | 跌={r['下跌概率(做空)']:.4f} "
            f"(区间:{r['模型最低']:.4f}~{r['模型最高']:.4f}) | {r['分支触发指令']}{consensus_tag}"
        )

    bull_branches = branch_df[branch_df["分支触发指令"] == "【触发看多 LONG】"]
    bear_branches = branch_df[branch_df["分支触发指令"] == "【触发看空 SHORT】"]

    print("\n" + "-" * 128)
    print("【下一小时实盘触发临界点摘要（已计入跨JST断层门槛与破位熔断）】")
    if len(bull_branches) > 0:
        min_p, max_p = bull_branches["假定下小时收盘价"].min(), bull_branches["假定下小时收盘价"].max()
        min_pip, max_pip = bull_branches["偏移(pips)"].min(), bull_branches["偏移(pips)"].max()
        peak_row = bull_branches.loc[bull_branches["上涨概率(做多)"].idxmax()]
        print(
            f"  * 看多分支: 当下小时收盘位于 [{min_p:.3f} ~ {max_p:.3f}] ({min_pip:+d} ~ {max_pip:+d} pips) 时触发做多；"
            f"峰值概率 {peak_row['上涨概率(做多)']:.4f} @ {peak_row['假定下小时收盘价']:.3f}"
        )
    else:
        peak_row = branch_df.loc[branch_df["上涨概率(做多)"].idxmax()]
        print(
            f"  * 看多分支: 当前 [{BRANCH_PIP_MIN:+d}, {BRANCH_PIP_MAX:+d}] pips 区间内无放行触发点"
            f"（最高上涨概率 {peak_row['上涨概率(做多)']:.4f} @ {peak_row['假定下小时收盘价']:.3f}，状态: {peak_row['风控判定说明']}）"
        )

    if len(bear_branches) > 0:
        min_p, max_p = bear_branches["假定下小时收盘价"].min(), bear_branches["假定下小时收盘价"].max()
        min_pip, max_pip = bear_branches["偏移(pips)"].min(), bear_branches["偏移(pips)"].max()
        peak_row = bear_branches.loc[bear_branches["下跌概率(做空)"].idxmax()]
        print(
            f"  * 看空分支: 当下小时收盘位于 [{min_p:.3f} ~ {max_p:.3f}] ({min_pip:+d} ~ {max_pip:+d} pips) 时触发做空；"
            f"峰值下跌概率 {peak_row['下跌概率(做空)']:.4f} @ {peak_row['假定下小时收盘价']:.3f}"
        )
    else:
        peak_row = branch_df.loc[branch_df["下跌概率(做空)"].idxmax()]
        print(
            f"  * 看空分支: 当前 [{BRANCH_PIP_MIN:+d}, {BRANCH_PIP_MAX:+d}] pips 区间内无放行触发点"
            f"（最高下跌概率 {peak_row['下跌概率(做空)']:.4f} @ {peak_row['假定下小时收盘价']:.3f}，状态: {peak_row['风控判定说明']}）"
        )

    saved_branch = safe_to_csv(branch_df.drop(columns=["Veto_Long", "Veto_Short"]), BRANCH_OUTPUT_CSV)
    print(f"\n[文件导出] 历史推理表 -> {saved_hist}")
    print(f"[文件导出] 下一小时价格分支表 -> {saved_branch}")

    # 校验 .pt 权重哈希零变化
    hash_after = calc_file_sha256(WEIGHT_PATH)
    assert hash_before == hash_after, "警告：权重文件 SHA-256 发生变化！"
    print(f"[完整性确认] 推理结束，{WEIGHT_PATH.name} SHA-256 校验完全一致，零修改。", flush=True)


if __name__ == "__main__":
    main()