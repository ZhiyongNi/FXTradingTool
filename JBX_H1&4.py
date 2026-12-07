import os
import platform
import subprocess
import sys

# ==============================================================================
# 0. 计算硬件切换总控台（NVIDIA GPU CUDA / Intel CPU 一键切换）
# ==============================================================================
HARDWARE_CONFIG = {
    # 运行设备模式: "auto" | "cuda" | "cpu"
    "device_mode": "auto",

    # ---------------- NVIDIA GPU (RTX 3080 Ti / 4090 D) 专属配置 ----------------
    "cuda_device_id": 0,              # GPU 卡号（单卡默认 0）
    "cuda_use_tf32": True,            # 开启 Ampere/Ada TensorFloat-32 矩阵加速
    "cuda_use_bf16_amp": True,        # 开启 bfloat16 混合精度训练
    "cuda_use_channels_last": True,   # NHWC 内存排布加速 Tensor Core 卷积
    "cuda_use_torch_compile": False,  # 79万参数小模型关闭 compile，避免8次重复编译等待
    "cuda_batch_size": 64,            # GPU 训练批大小
    "cuda_infer_batch_size": 256,     # GPU 推理批大小

    # ---------------- Intel CPU (oneDNN / AVX2 / AVX-512 / AMX) 专属配置 ----------------
    "cpu_num_threads": 0,             # 0 = 自动设为物理核心数
    "cpu_use_onednn": True,           # 启用 Intel oneDNN (MKL-DNN) 底层指令集加速
    "cpu_use_bf16_amp": False,        # Intel CPU bfloat16 混合精度
    "cpu_use_channels_last": True,    # CPU oneDNN NHWC 缓存优化
    "cpu_batch_size": 64,             # CPU 训练批大小
    "cpu_infer_batch_size": 128,      # CPU 推理批大小
    "cpu_seeds_override": None,       # None = 与 GPU 保持一致的 8 模型集成
}


def _detect_physical_cores() -> int:
    try:
        import psutil
        phys = psutil.cpu_count(logical=False)
        if phys and phys > 0:
            return int(phys)
    except Exception:
        pass

    if os.path.exists("/proc/cpuinfo"):
        try:
            phys_cores = set()
            phys_id, core_id = None, None
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":", 1)[1].strip()
                    elif line.strip() == "" and phys_id is not None and core_id is not None:
                        phys_cores.add((phys_id, core_id))
                        phys_id, core_id = None, None
            if phys_cores:
                return len(phys_cores)
        except Exception:
            pass

    logical = os.cpu_count() or 4
    return max(1, logical // 2) if logical >= 4 else logical


def _get_cpu_brand_name() -> str:
    if sys.platform.startswith("win"):
        try:
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "Name"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip() != "Name"]
            if lines:
                return lines[0]
        except Exception:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Intel/x86_64 CPU"


def _init_runtime_env_before_torch(hw_cfg: dict) -> int:
    """必须在 import torch 之前配置环境变量（强制修复 AutoDL 空 OMP_NUM_THREADS）"""
    mode = str(hw_cfg.get("device_mode", "auto")).lower().strip()
    if mode == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    req_threads = int(hw_cfg.get("cpu_num_threads", 0))
    n_threads = req_threads if req_threads > 0 else _detect_physical_cores()
    n_threads = max(1, min(n_threads, 16))

    for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        cur_val = os.environ.get(env_key, "").strip()
        if not cur_val.isdigit() or int(cur_val) <= 0:
            os.environ[env_key] = str(n_threads)

    os.environ["KMP_BLOCKTIME"] = "1"
    os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
    return n_threads


_RESOLVED_CPU_THREADS = _init_runtime_env_before_torch(HARDWARE_CONFIG)

import copy
import gc
import hashlib
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings(
    "ignore",
    message=r"The epoch parameter in `scheduler\.step\(\)` was not necessary",
    category=UserWarning,
)


# ==============================================================================
# 1. 计算后端解析与硬件加速初始化
# ==============================================================================
def setup_compute_backend(hw_cfg: dict) -> dict:
    mode = str(hw_cfg.get("device_mode", "auto")).lower().strip()
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"不支持的 device_mode='{mode}'，请设置为 'auto'、'cuda' 或 'cpu'。")

    cuda_avail = torch.cuda.is_available()
    if mode == "cuda":
        if not cuda_avail:
            raise RuntimeError("HARDWARE_CONFIG['device_mode'] 已设为 'cuda'，但未检测到可用 GPU。")
        use_cuda = True
    elif mode == "cpu":
        use_cuda = False
    else:
        use_cuda = cuda_avail

    if use_cuda:
        dev_id = int(hw_cfg.get("cuda_device_id", 0))
        device = torch.device(f"cuda:{dev_id}")
        torch.cuda.set_device(device)

        use_tf32 = bool(hw_cfg.get("cuda_use_tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high" if use_tf32 else "highest")

        amp_enabled = bool(hw_cfg.get("cuda_use_bf16_amp", True) and torch.cuda.is_bf16_supported())
        amp_dtype = torch.bfloat16
        use_channels_last = bool(hw_cfg.get("cuda_use_channels_last", True))
        use_torch_compile = bool(hw_cfg.get("cuda_use_torch_compile", False))
        batch_size = int(hw_cfg.get("cuda_batch_size", 64))
        infer_batch_size = int(hw_cfg.get("cuda_infer_batch_size", 256))
        seeds_override = None

        hw_name = torch.cuda.get_device_name(dev_id)
        accel_summary = (
            f"TF32={'ON' if use_tf32 else 'OFF'} | "
            f"AMP={'BF16' if amp_enabled else 'FP32'} | "
            f"ChannelsLast={'ON' if use_channels_last else 'OFF'} | "
            f"torch.compile={'ON' if use_torch_compile else 'OFF'}"
        )
    else:
        device = torch.device("cpu")
        n_threads = _RESOLVED_CPU_THREADS
        torch.set_num_threads(n_threads)

        use_onednn = bool(hw_cfg.get("cpu_use_onednn", True))
        if hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = use_onednn

        cpu_bf16_ok = (
            hasattr(torch, "cpu")
            and hasattr(torch.cpu, "is_bf16_supported")
            and torch.cpu.is_bf16_supported()
        )
        amp_enabled = bool(hw_cfg.get("cpu_use_bf16_amp", False) and cpu_bf16_ok)
        amp_dtype = torch.bfloat16
        use_channels_last = bool(hw_cfg.get("cpu_use_channels_last", True))
        use_torch_compile = False
        batch_size = int(hw_cfg.get("cpu_batch_size", 64))
        infer_batch_size = int(hw_cfg.get("cpu_infer_batch_size", 128))
        seeds_override = hw_cfg.get("cpu_seeds_override", None)

        hw_name = f"{_get_cpu_brand_name()} ({n_threads} 物理线程)"
        accel_summary = (
            f"oneDNN={'ON' if use_onednn else 'OFF'} | "
            f"精度={'BF16-AMP' if amp_enabled else 'FP32'} | "
            f"ChannelsLast={'ON' if use_channels_last else 'OFF'} | "
            f"Threads={n_threads}"
        )

    return {
        "device": device,
        "is_cuda": use_cuda,
        "hw_name": hw_name,
        "accel_summary": accel_summary,
        "amp_enabled": amp_enabled,
        "amp_dtype": amp_dtype,
        "use_channels_last": use_channels_last,
        "use_torch_compile": use_torch_compile,
        "batch_size": batch_size,
        "infer_batch_size": infer_batch_size,
        "seeds_override": tuple(seeds_override) if seeds_override is not None else None,
    }


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_pip_multiplier(df: pd.DataFrame, override: float | None = None) -> float:
    if override is not None:
        return float(override)
    return 100.0 if float(df["Close"].median()) > 20.0 else 10000.0


def resolve_signal_thresholds(
    probs: pd.Series,
    use_quantile: bool = False,
    bull_param: float = 0.80,
    bear_param: float = 0.20,
    neutral_line: float = 0.50,
) -> tuple[float, float, str, str]:
    if use_quantile and len(probs) > 0:
        bull_q_val = float(probs.quantile(bull_param))
        bear_q_val = float(probs.quantile(bear_param))
        bull_th = max(bull_q_val, neutral_line)
        bear_th = min(bear_q_val, neutral_line)
        bull_desc = f"分位数双门槛 max(Q{int(bull_param*100)}={bull_q_val:.4f}, {neutral_line:.2f}) -> >= {bull_th:.4f}"
        bear_desc = f"分位数双门槛 min(Q{int(bear_param*100)}={bear_q_val:.4f}, {neutral_line:.2f}) -> <= {bear_th:.4f}"
    else:
        bull_th = max(float(bull_param), neutral_line)
        bear_th = min(float(bear_param), neutral_line)
        bull_desc = f"基础硬门槛 >= {bull_th:.2f}"
        bear_desc = f"基础硬门槛 <= {bear_th:.2f}"
    return bull_th, bear_th, bull_desc, bear_desc


# ==============================================================================
# 2. 小时级 CSV 专用加载器
# ==============================================================================
def load_hourly_fx_csv(filepath: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(filepath, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding="gbk")

    df.columns = [c.strip() for c in df.columns]
    rename_map = {
        "日期": "Datetime", "时间": "Datetime", "Date": "Datetime", "DATE": "Datetime", "Time": "Datetime",
        "开盘价": "Open", "开盘": "Open", "PX_OPEN": "Open", "OPEN": "Open",
        "最高价": "High", "最高": "High", "PX_HIGH": "High", "HIGH": "High",
        "最低价": "Low",  "最低": "Low",  "PX_LOW": "Low",   "LOW": "Low",
        "收盘价": "Close","收盘": "Close","PX_LAST": "Close", "CLOSE": "Close",
        "成交量": "Volume","Volume": "Volume","TickVolume": "Volume",
    }
    df = df.rename(columns=rename_map)

    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df = df.dropna(subset=["Datetime"]).drop_duplicates(subset=["Datetime"])
    df = df.set_index("Datetime").sort_index()

    req_cols = ["Open", "High", "Low", "Close"]
    for col in req_cols + (["Volume"] if "Volume" in df.columns else []):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=req_cols)
    df = df[(df["High"] - df["Low"]) > 0]
    return df


# ==============================================================================
# 3. 高分辨率三通道亚像素渲染器（新增 JST 08:00 / 17:00 制度断层脉冲线）
# ==============================================================================
def render_precision_jbx_image(
    ohlc_window: np.ndarray,
    ma_fast: np.ndarray,
    ma_mid: np.ndarray,
    ma_slow: np.ndarray,
    act_window: np.ndarray,
    hours_window: np.ndarray,
    jst_hours_window: np.ndarray | None = None,
    mark_session_faults: bool = True,
    img_height: int = 128,
) -> np.ndarray:
    """
    Channel 0: K线 OHLC 亚像素几何形态
    Channel 1: 快/中/慢三均线亚像素轨迹
    Channel 2: 活跃度柱状图 + UTC 时钟编码 + JST 08:00/17:00 制度断层竖线与东京时段状态带
    """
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

        # Channel 0: OHLC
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

        # Channel 1: 均线
        if not np.isnan(ma_fast[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_fast[d]), col_o, 1.0)
        if not np.isnan(ma_mid[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_mid[d]), col_m, 1.0)
        if not np.isnan(ma_slow[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_slow[d]), col_c, 1.0)

        # Channel 2: 活跃度 + 时间周期 + 制度断层脉冲
        r_a = act_to_row(act_window[d])
        img[2, r_a:img_height, col_m] = 1.0
        rad = 2.0 * np.pi * (hours_window[d] / 24.0)
        img[2, 0:4, col_o] = float(0.5 * (np.sin(rad) + 1.0))
        img[2, 0:4, col_c] = float(0.5 * (np.cos(rad) + 1.0))

        if mark_session_faults and jst_hours_window is not None:
            jh = int(jst_hours_window[d])
            # 东京日盘状态带 (JST 08:00 - 16:59)
            is_tokyo = 1.0 if (8 <= jh < 17) else 0.0
            img[2, 4:7, col_o : col_c + 1] = 0.75 if is_tokyo > 0.5 else 0.15

            # JST 08:00 东京开盘/日银干预制度断层脉冲竖线
            if jh == 8:
                img[2, 8:price_h:2, col_o] = 1.0
            # JST 17:00 东京收盘/伦敦交接制度断层脉冲竖线
            elif jh == 17:
                img[2, 9:price_h:2, col_c] = 0.85

    return img


# ==============================================================================
# 4. 严格因果 JST 对齐 4H 聚合 + 9 维跨时段/破位状态特征 + 非对称样本权重
# ==============================================================================
def precompute_causal_4h_index(
    index: pd.DatetimeIndex,
    ohlc: np.ndarray,
    act: np.ndarray,
    hours: np.ndarray,
    anchor_offset_hours: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    默认 anchor_offset_hours=3（UTC 03/07/11/15/19/23），严格对应日本时间：
    JST 00:00 / 04:00 / 08:00 / 12:00 / 16:00 / 20:00。
    确保 JST 08:00 开盘切分点绝不与隔夜美盘混入同一根 4H K 线。
    """
    shifted = index - pd.Timedelta(hours=anchor_offset_hours)
    shifted_ns = (
        shifted.as_unit("ns").asi8
        if hasattr(shifted, "as_unit")
        else shifted.astype("datetime64[ns]").asi8
    )
    four_h_ns = 4 * 3600 * 10**9
    bucket_id = shifted_ns // four_h_ns

    change_mask = np.empty(len(bucket_id), dtype=bool)
    change_mask[0] = True
    change_mask[1:] = bucket_id[1:] != bucket_id[:-1]
    bucket_starts = np.flatnonzero(change_mask)
    bucket_ends = np.empty_like(bucket_starts)
    bucket_ends[:-1] = bucket_starts[1:]
    bucket_ends[-1] = len(bucket_id)

    n_buckets = len(bucket_starts)
    closed_4h_ohlc = np.empty((n_buckets, 4), dtype=np.float64)
    closed_4h_act = np.empty(n_buckets, dtype=np.float64)
    closed_4h_hours = np.empty(n_buckets, dtype=np.float64)

    for b in range(n_buckets):
        s, e = bucket_starts[b], bucket_ends[b]
        closed_4h_ohlc[b, 0] = ohlc[s, 0]
        closed_4h_ohlc[b, 1] = ohlc[s:e, 1].max()
        closed_4h_ohlc[b, 2] = ohlc[s:e, 2].min()
        closed_4h_ohlc[b, 3] = ohlc[e - 1, 3]
        closed_4h_act[b] = act[s:e].sum()
        closed_4h_hours[b] = hours[s]

    t_to_bucket = np.cumsum(change_mask) - 1
    return bucket_starts, closed_4h_ohlc, closed_4h_act, closed_4h_hours, t_to_bucket


def assemble_causal_4h_window(
    t: int,
    window_size_4h: int,
    ohlc_1h: np.ndarray,
    act_1h: np.ndarray,
    hours_1h: np.ndarray,
    bucket_starts: np.ndarray,
    closed_4h_ohlc: np.ndarray,
    closed_4h_act: np.ndarray,
    closed_4h_hours: np.ndarray,
    t_to_bucket: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    b_idx = int(t_to_bucket[t])
    if b_idx < window_size_4h - 1:
        return None

    s = int(bucket_starts[b_idx])
    n_in_cur = t - s + 1
    bar_progress = min(n_in_cur / 4.0, 1.0)

    hist_start = b_idx - (window_size_4h - 1)
    w_ohlc = np.empty((window_size_4h, 4), dtype=np.float64)
    w_act = np.empty(window_size_4h, dtype=np.float64)
    w_hours = np.empty(window_size_4h, dtype=np.float64)

    w_ohlc[:-1] = closed_4h_ohlc[hist_start:b_idx]
    w_act[:-1] = closed_4h_act[hist_start:b_idx]
    w_hours[:-1] = closed_4h_hours[hist_start:b_idx]

    w_ohlc[-1, 0] = ohlc_1h[s, 0]
    w_ohlc[-1, 1] = ohlc_1h[s : t + 1, 1].max()
    w_ohlc[-1, 2] = ohlc_1h[s : t + 1, 2].min()
    w_ohlc[-1, 3] = ohlc_1h[t, 3]
    w_act[-1] = act_1h[s : t + 1].sum()
    w_hours[-1] = hours_1h[s]

    return w_ohlc, w_act, w_hours, float(bar_progress)


def _rolling_mean_1d(arr: np.ndarray, win: int) -> np.ndarray:
    return pd.Series(arr).rolling(window=win, min_periods=1).mean().to_numpy()


def compute_regime_and_session_table(
    raw_1h: pd.DataFrame,
    pip_mult: float,
    horizon: int = 8,
    jst_offset_hours: int = 9,
) -> pd.DataFrame:
    """
    计算严格因果的跨时段断层标记与多周期趋势破位指标（供特征构建与实盘执行风控共享）。
    """
    df = pd.DataFrame(index=raw_1h.index)
    jst_times = df.index + pd.Timedelta(hours=jst_offset_hours)
    jst_hours = jst_times.hour.to_numpy()
    df["JST_Hour"] = jst_hours
    df["Is_Tokyo_Session"] = ((jst_hours >= 8) & (jst_hours < 17)).astype(np.float32)

    # 预判未来 horizon=8 小时持仓窗口是否跨越 JST 08:00 或 JST 17:00 断层
    # 注意：未来时钟刻度（接下来 8 小时会出现哪些小时）是已知的日历确定量，不含未来价格泄露
    cross_08 = np.zeros(len(df), dtype=np.float32)
    cross_17 = np.zeros(len(df), dtype=np.float32)
    for t in range(len(df)):
        cur_jh = int(jst_hours[t])
        future_clock_hours = [(cur_jh + k) % 24 for k in range(1, horizon + 1)]
        if 8 in future_clock_hours:
            cross_08[t] = 1.0
        if 17 in future_clock_hours:
            cross_17[t] = 1.0
    df["Will_Cross_JST08"] = cross_08
    df["Will_Cross_JST17"] = cross_17

    # 分时段相对波幅倍数：当前 1H 波幅 / 同 JST 小时过去 20 个交易日中位波幅（专抓日银干预异常脉冲）
    bar_range = (raw_1h["High"] - raw_1h["Low"]).to_numpy(dtype=np.float64)
    session_med = (
        pd.Series(bar_range, index=df.index)
        .groupby(jst_hours)
        .transform(lambda s: s.rolling(20, min_periods=3).median().shift(1))
        .bfill()
        .fillna(np.median(bar_range))
        .to_numpy(dtype=np.float64)
    )
    df["Session_Rel_Vol"] = np.clip(bar_range / np.maximum(session_med, 1e-8), 0.0, 5.0) / 5.0

    # 中期趋势与破位状态指标（严格向后滚动，零未来函数）
    close_s = raw_1h["Close"]
    high_s = raw_1h["High"]
    low_s = raw_1h["Low"]

    atr_24 = (high_s - low_s).rolling(24, min_periods=1).mean().clip(lower=1e-6)
    ma_72 = close_s.rolling(72, min_periods=1).mean()  # 3日均线 (~18根4H)
    ma72_slope = ma_72 - ma_72.shift(12).fillna(ma_72)

    low_120 = low_s.rolling(120, min_periods=1).min().shift(1).bfill()   # 前5日最低点
    high_120 = high_s.rolling(120, min_periods=1).max().shift(1).bfill() # 前5日最高点
    span_120 = (high_120 - low_120).clip(lower=1e-6)

    ret_8h_pips = (close_s - close_s.shift(8).bfill()) * pip_mult

    df["ATR_24"] = atr_24
    df["MA72_1H"] = ma_72
    df["MA72_Slope_Pips"] = ma72_slope * pip_mult
    df["Low_120H"] = low_120
    df["High_120H"] = high_120
    df["Ret_8H_Pips"] = ret_8h_pips

    # 归一化网络特征 (全部有界化至 [-1, 1] 或 [0, 1])
    df["Feat_MA72_Slope_ATR"] = np.tanh((ma72_slope / atr_24) * 1.5).astype(np.float32)
    df["Feat_Dist_MA72_ATR"] = np.tanh(((close_s - ma_72) / atr_24) * 0.5).astype(np.float32)
    # 相对前5日通道的位置：跌破前5日新低时压向 -1.0，突破新高时推向 +1.0
    raw_donchian = 2.0 * ((close_s - low_120) / span_120) - 1.0
    df["Feat_Donchian_5D"] = np.tanh(raw_donchian * 1.2).astype(np.float32)
    df["Feat_Ret8H_ATR"] = np.tanh(((close_s - close_s.shift(8).bfill()) / atr_24) * 0.4).astype(np.float32)

    return df


def build_dual_scale_dataset(
    df: pd.DataFrame,
    window_size_1h: int = 72,
    window_size_4h: int = 72,
    horizon: int = 8,
    ma_window_1h: int = 24,
    ma_window_4h: int = 18,
    min_move_pips: float = 10.0,
    max_gap_hours: float = 12.0,
    img_height: int = 128,
    anchor_offset_hours: int = 3,
    jst_offset_hours: int = 9,
    pip_multiplier: float | None = None,
    cache_dir: str = ".tensor_cache",
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DatetimeIndex,
    pd.DatetimeIndex,
    np.ndarray,
]:
    pip_mult = infer_pip_multiplier(df, override=pip_multiplier)
    sig_raw = (
        f"dual_jbx_jst_v3_{len(df)}_{df.index.min()}_{df.index.max()}_{df['Close'].iloc[-1]}_"
        f"{window_size_1h}_{window_size_4h}_{horizon}_{ma_window_1h}_{ma_window_4h}_"
        f"{min_move_pips}_{max_gap_hours}_{img_height}_{anchor_offset_hours}_{jst_offset_hours}_{pip_mult}"
    )
    cache_key = hashlib.md5(sig_raw.encode("utf-8")).hexdigest()[:12]
    cache_path = Path(cache_dir) / f"jbx_dual_tensors_{cache_key}.npz"

    if cache_path.exists():
        t0 = time.perf_counter()
        cached = np.load(cache_path, allow_pickle=True)
        X1_arr = cached["X_1h"]
        if len(X1_arr) > 0:
            X4_arr = cached["X_4h"]
            Ctx_arr = cached["Ctx"]
            W_arr = cached["Sample_Weights"]
            y_arr = cached["y"]
            dt_idx = pd.to_datetime(cached["valid_times"])
            exit_idx = pd.to_datetime(cached["exit_times"])
            ret_arr = cached["fwd_rets"]
            print(
                f"[双流张量缓存命中] 秒读 JST断层增强张量 ({cache_path.name}) | "
                f"样本={len(X1_arr)} | Ctx维度={Ctx_arr.shape[1]} | 耗时={time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            return X1_arr, X4_arr, Ctx_arr, W_arr, y_arr, dt_idx, exit_idx, ret_arr

    t0 = time.perf_counter()
    data = df.sort_index().copy()
    data["MA_Fast"] = data["Close"].rolling(window=max(4, ma_window_1h // 3), min_periods=1).mean()
    data["MA_Mid"] = data["Close"].rolling(window=ma_window_1h, min_periods=1).mean()
    data["MA_Slow"] = data["Close"].rolling(window=ma_window_1h * 2, min_periods=1).mean()

    if "Volume" in data.columns and data["Volume"].sum() > 0:
        data["Activity"] = data["Volume"].astype(float)
    else:
        data["Activity"] = (data["High"] - data["Low"]) * pip_mult

    data["Fwd_Pips"] = (data["Close"].shift(-horizon) - data["Close"]) * pip_mult
    data["Fwd_Ret"] = data["Close"].shift(-horizon) / data["Close"] - 1.0
    data["Exit_Time"] = data.index.to_series().shift(-horizon)
    data["Horizon_Hours"] = (
        (data["Exit_Time"] - data.index.to_series()).dt.total_seconds() / 3600.0
    )

    regime_df = compute_regime_and_session_table(
        data, pip_mult=pip_mult, horizon=horizon, jst_offset_hours=jst_offset_hours
    )

    ohlc_all = data[["Open", "High", "Low", "Close"]].values
    ma_fast_all = data["MA_Fast"].values
    ma_mid_all = data["MA_Mid"].values
    ma_slow_all = data["MA_Slow"].values
    act_all = data["Activity"].values
    hours_all = data.index.hour.values + data.index.minute.values / 60.0
    jst_hours_all = regime_df["JST_Hour"].values
    fwd_pips_all = data["Fwd_Pips"].values
    fwd_ret_all = data["Fwd_Ret"].values
    span_hours_all = data["Horizon_Hours"].values
    times_all = data.index
    exit_times_all = data["Exit_Time"].values

    is_tokyo_all = regime_df["Is_Tokyo_Session"].values
    cross08_all = regime_df["Will_Cross_JST08"].values
    cross17_all = regime_df["Will_Cross_JST17"].values
    sess_vol_all = regime_df["Session_Rel_Vol"].values
    slope_atr_all = regime_df["Feat_MA72_Slope_ATR"].values
    dist_atr_all = regime_df["Feat_Dist_MA72_ATR"].values
    donchian_all = regime_df["Feat_Donchian_5D"].values
    ret8h_atr_all = regime_df["Feat_Ret8H_ATR"].values

    b_starts, c4_ohlc, c4_act, c4_hours, t2b = precompute_causal_4h_index(
        times_all, ohlc_all, act_all, hours_all, anchor_offset_hours=anchor_offset_hours
    )

    fast_4h_win = max(3, ma_window_4h // 3)
    slow_4h_win = ma_window_4h * 2

    X1_list, X4_list, ctx_list, w_list, y_list, dt_list, exit_dt_list, ret_list = (
        [], [], [], [], [], [], [], []
    )
    start_t = max(window_size_1h - 1, window_size_4h * 3)

    for t in range(start_t, len(data) - horizon):
        pips = fwd_pips_all[t]
        span_h = span_hours_all[t]
        if np.isnan(pips) or np.isnan(span_h):
            continue
        if span_h > horizon + max_gap_hours:
            continue
        if abs(pips) < min_move_pips:
            continue

        res_4h = assemble_causal_4h_window(
            t=t,
            window_size_4h=window_size_4h,
            ohlc_1h=ohlc_all,
            act_1h=act_all,
            hours_1h=hours_all,
            bucket_starts=b_starts,
            closed_4h_ohlc=c4_ohlc,
            closed_4h_act=c4_act,
            closed_4h_hours=c4_hours,
            t_to_bucket=t2b,
        )
        if res_4h is None:
            continue

        w4_ohlc, w4_act, w4_hours, bar_progress = res_4h
        w4_close = w4_ohlc[:, 3]
        ma4_fast = _rolling_mean_1d(w4_close, fast_4h_win)
        ma4_mid = _rolling_mean_1d(w4_close, ma_window_4h)
        ma4_slow = _rolling_mean_1d(w4_close, slow_4h_win)

        s1 = t - window_size_1h + 1
        e1 = t + 1
        w1_ohlc = ohlc_all[s1:e1]

        # 1H 微观图显式绘制 JST 08:00 / 17:00 制度断层竖线与东京时段状态带
        img_1h = render_precision_jbx_image(
            ohlc_window=w1_ohlc,
            ma_fast=ma_fast_all[s1:e1],
            ma_mid=ma_mid_all[s1:e1],
            ma_slow=ma_slow_all[s1:e1],
            act_window=act_all[s1:e1],
            hours_window=hours_all[s1:e1],
            jst_hours_window=jst_hours_all[s1:e1],
            mark_session_faults=True,
            img_height=img_height,
        )
        # 4H 中观图保持纯粹几何结构
        img_4h = render_precision_jbx_image(
            ohlc_window=w4_ohlc,
            ma_fast=ma4_fast,
            ma_mid=ma4_mid,
            ma_slow=ma4_slow,
            act_window=w4_act,
            hours_window=w4_hours,
            jst_hours_window=None,
            mark_session_faults=False,
            img_height=img_height,
        )

        # 9 维因果跨时段与破位状态向量
        ctx_vec = np.array(
            [
                bar_progress,
                is_tokyo_all[t],
                cross08_all[t],
                cross17_all[t],
                sess_vol_all[t],
                slope_atr_all[t],
                dist_atr_all[t],
                donchian_all[t],
                ret8h_atr_all[t],
            ],
            dtype=np.float32,
        )

        # 非对称训练样本权重：
        # 1) 持仓跨 JST 08:00 或 17:00 断层的样本降权 (0.45x)，避免体制切换噪声破坏卷积核
        # 2) JST 08:00-10:59 东京定调窗口加权 (1.25x)
        # 3) 大级别单边行情 (|Fwd_Pips| >= 45 pips) 加权 (2.0x)
        sw = 1.0
        if cross08_all[t] > 0.5 or cross17_all[t] > 0.5:
            sw *= 0.45
        elif int(jst_hours_all[t]) in (8, 9, 10):
            sw *= 1.25
        if abs(pips) >= 45.0:
            sw *= 2.0

        X1_list.append(img_1h)
        X4_list.append(img_4h)
        ctx_list.append(ctx_vec)
        w_list.append(sw)
        y_list.append(1.0 if pips > 0.0 else 0.0)
        dt_list.append(times_all[t])
        exit_dt_list.append(exit_times_all[t])
        ret_list.append(fwd_ret_all[t])

    X1_arr = np.asarray(X1_list, dtype=np.float32)
    X4_arr = np.asarray(X4_list, dtype=np.float32)
    Ctx_arr = np.asarray(ctx_list, dtype=np.float32)
    W_arr = np.asarray(w_list, dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.float32)
    dt_idx = pd.DatetimeIndex(dt_list)
    exit_idx = pd.DatetimeIndex(exit_dt_list)
    ret_arr = np.asarray(ret_list, dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        X_1h=X1_arr,
        X_4h=X4_arr,
        Ctx=Ctx_arr,
        Sample_Weights=W_arr,
        y=y_arr,
        valid_times=dt_idx.astype(str).to_numpy(),
        exit_times=exit_idx.astype(str).to_numpy(),
        fwd_rets=ret_arr,
    )
    print(
        f"[双流张量渲染并缓存] 样本={len(X1_arr)} | Ctx维度={Ctx_arr.shape[1]} | "
        f"渲染耗时={time.perf_counter()-t0:.2f}s | 已缓存至 {cache_path}",
        flush=True,
    )
    return X1_arr, X4_arr, Ctx_arr, W_arr, y_arr, dt_idx, exit_idx, ret_arr


# ==============================================================================
# 5. 端到端不对称双流门控网络（1H 微观主干 + 4H 中观 FiLM 条件调制）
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


def apply_left_history_cutout(
    x_4h: torch.Tensor,
    p: float = 0.5,
    max_width_ratio: float = 0.35,
    history_region_ratio: float = 0.65,
) -> torch.Tensor:
    if torch.rand(1).item() > p:
        return x_4h
    W = x_4h.shape[-1]
    hist_w = int(W * history_region_ratio)
    min_w = max(1, int(hist_w * 0.15))
    max_w = max(min_w + 1, int(hist_w * max_width_ratio))
    cut_w = int(torch.randint(min_w, max_w, (1,)).item())
    x0 = int(torch.randint(0, max(1, hist_w - cut_w), (1,)).item())
    out = x_4h.clone()
    out[:, :, :, x0 : x0 + cut_w] = 0.0
    return out


class DualStreamJBXResNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        channels_1h: tuple[int, int, int, int] = (20, 40, 80, 112),
        channels_4h: tuple[int, int, int, int] = (12, 24, 48, 64),
        feat_dim_1h: int = 96,
        feat_dim_4h: int = 48,
        ctx_dim: int = 9,
        dropout_p: float = 0.40,
        dropout_4h_p: float = 0.45,
    ):
        super().__init__()
        self.channels_1h = tuple(channels_1h)
        self.channels_4h = tuple(channels_4h)
        self.feat_dim = int(feat_dim_1h)
        self.feat_dim_4h = int(feat_dim_4h)
        self.ctx_dim = int(ctx_dim)

        # 1. 主干流：1H x 72
        c1, c2, c3, c4 = self.channels_1h
        self.stage1_1h = ResConvBlock(in_channels, c1, pool_size=(2, 1))
        self.stage2_1h = ResConvBlock(c1, c2, pool_size=(2, 2))
        self.stage3_1h = ResConvBlock(c2, c3, pool_size=(2, 2))
        self.stage4_1h = ResConvBlock(c3, c4, pool_size=(2, 2))

        self.global_pool_1h = nn.AdaptiveAvgPool2d((2, 6))
        self.recent_pool_1h = nn.AdaptiveAvgPool2d((2, 2))
        in_linear_1h = c4 * (2 * 6 + 2 * 2)
        self.feature_proj_1h = nn.Sequential(
            nn.Dropout(p=dropout_p * 0.5),
            nn.Linear(in_linear_1h, feat_dim_1h),
            nn.LayerNorm(feat_dim_1h),
            nn.SiLU(inplace=True),
        )

        # 2. 条件流：4H x 72
        d1, d2, d3, d4 = self.channels_4h
        self.stage1_4h = ResConvBlock(in_channels, d1, pool_size=(2, 1))
        self.stage2_4h = ResConvBlock(d1, d2, pool_size=(2, 2))
        self.stage3_4h = ResConvBlock(d2, d3, pool_size=(2, 2))
        self.stage4_4h = ResConvBlock(d3, d4, pool_size=(2, 2))

        self.global_pool_4h = nn.AdaptiveAvgPool2d((2, 6))
        self.recent_pool_4h = nn.AdaptiveAvgPool2d((2, 2))
        in_linear_4h = d4 * (2 * 6 + 2 * 2)
        self.feature_proj_4h = nn.Sequential(
            nn.Dropout(p=dropout_4h_p),
            nn.Linear(in_linear_4h, feat_dim_4h),
            nn.LayerNorm(feat_dim_4h),
            nn.SiLU(inplace=True),
        )

        # 3. 9 维跨时段与趋势破位状态编码器
        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
        )

        # 4. 跨尺度 FiLM 门控生成器: [z_4h (48) + z_ctx (32)] -> (gamma, beta)
        self.film_generator = nn.Sequential(
            nn.Linear(feat_dim_4h + 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout_4h_p * 0.6),
            nn.Linear(64, feat_dim_1h * 2),
        )
        nn.init.zeros_(self.film_generator[-1].weight)
        nn.init.zeros_(self.film_generator[-1].bias)

        # 5. 统一分类头
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(feat_dim_1h, 1)

    def count_parameters(self) -> tuple[int, int, int]:
        p_1h = sum(
            p.numel()
            for m in (self.stage1_1h, self.stage2_1h, self.stage3_1h, self.stage4_1h, self.feature_proj_1h)
            for p in m.parameters()
        )
        p_4h = sum(
            p.numel()
            for m in (self.stage1_4h, self.stage2_4h, self.stage3_4h, self.stage4_4h, self.feature_proj_4h)
            for p in m.parameters()
        )
        p_total = sum(p.numel() for p in self.parameters())
        return p_total, p_1h, p_4h

    def extract_features(
        self, x_1h: torch.Tensor, x_4h: torch.Tensor, ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self.stage4_1h(self.stage3_1h(self.stage2_1h(self.stage1_1h(x_1h))))
        g1 = self.global_pool_1h(f1).flatten(1)
        r1 = self.recent_pool_1h(f1[:, :, :, -min(3, f1.shape[-1]):]).flatten(1)
        z_1h = self.feature_proj_1h(torch.cat([g1, r1], dim=1))

        f4 = self.stage4_4h(self.stage3_4h(self.stage2_4h(self.stage1_4h(x_4h))))
        g4 = self.global_pool_4h(f4).flatten(1)
        r4 = self.recent_pool_4h(f4[:, :, :, -min(3, f4.shape[-1]):]).flatten(1)
        z_4h = self.feature_proj_4h(torch.cat([g4, r4], dim=1))

        z_ctx = self.ctx_net(ctx)
        gamma_raw, beta = self.film_generator(torch.cat([z_4h, z_ctx], dim=1)).chunk(2, dim=1)
        gamma = 1.0 + torch.tanh(gamma_raw)
        z_mod = gamma * z_1h + beta
        return z_mod, gamma

    def forward(self, x_1h: torch.Tensor, x_4h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        z_mod, _ = self.extract_features(x_1h, x_4h, ctx)
        return self.classifier(self.dropout(z_mod)).squeeze(-1)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema_model = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)


def build_dual_stream_optimizer(
    model: DualStreamJBXResNet,
    lr: float,
    weight_decay: float,
    fused: bool,
) -> torch.optim.AdamW:
    modules_4h = (
        model.stage1_4h,
        model.stage2_4h,
        model.stage3_4h,
        model.stage4_4h,
        model.feature_proj_4h,
    )
    params_4h = [p for m in modules_4h for p in m.parameters()]
    ids_4h = {id(p) for p in params_4h}
    params_main = [p for p in model.parameters() if id(p) not in ids_4h]

    return torch.optim.AdamW(
        [
            {"params": params_main, "lr": lr, "weight_decay": weight_decay},
            {"params": params_4h, "lr": lr * 0.5, "weight_decay": weight_decay * 2.0},
        ],
        eps=1e-8,
        fused=fused,
    )


# ==============================================================================
# 6. 自适应硬件双流集成训练与回测（支持样本加权损失）
# ==============================================================================
def train_and_backtest_dual_ensemble(
    X_1h: np.ndarray,
    X_4h: np.ndarray,
    Ctx: np.ndarray,
    sample_weights: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    exit_dates: pd.DatetimeIndex,
    fwd_rets: np.ndarray,
    backend_ctx: dict,
    train_end: str | pd.Timestamp = "2026-08-31 23:59:59",
    backtest_start: str | pd.Timestamp = "2026-09-01 00:00:00",
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808),
    channels_1h: tuple[int, int, int, int] = (20, 40, 80, 112),
    channels_4h: tuple[int, int, int, int] = (12, 24, 48, 64),
    feat_dim_1h: int = 96,
    feat_dim_4h: int = 48,
    epochs: int = 35,
    warmup_epochs: int = 4,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    dropout_p: float = 0.40,
    dropout_4h_p: float = 0.45,
    label_smoothing: float = 0.05,
    ema_decay: float = 0.992,
) -> tuple[pd.DataFrame, np.ndarray, list[DualStreamJBXResNet], dict]:
    device: torch.device = backend_ctx["device"]
    is_cuda: bool = backend_ctx["is_cuda"]
    amp_enabled: bool = backend_ctx["amp_enabled"]
    amp_dtype: torch.dtype = backend_ctx["amp_dtype"]
    use_channels_last: bool = backend_ctx["use_channels_last"]
    use_torch_compile: bool = backend_ctx["use_torch_compile"]
    batch_size: int = backend_ctx["batch_size"]
    infer_batch_size: int = backend_ctx["infer_batch_size"]

    if not is_cuda and backend_ctx.get("seeds_override") is not None:
        seeds = backend_ctx["seeds_override"]

    train_cutoff = pd.Timestamp(train_end)
    bt_start = pd.Timestamp(backtest_start)

    train_mask = (dates <= train_cutoff) & (exit_dates <= train_cutoff)
    if not np.any(train_mask):
        raise ValueError(f"在 train_end={train_cutoff} 之前没有可用的训练样本，请检查 CSV 时间范围。")

    bt_mask = dates >= bt_start
    if not np.any(bt_mask):
        raise ValueError(f"在 backtest_start={bt_start} 之后没有可用的回测样本，请检查 CSV 时间范围。")

    X1_train, X4_train, Ctx_train, W_train, y_train = (
        X_1h[train_mask],
        X_4h[train_mask],
        Ctx[train_mask],
        sample_weights[train_mask],
        y[train_mask],
    )
    dates_train = dates[train_mask]

    X1_bt, X4_bt, Ctx_bt, y_bt = (
        X_1h[bt_mask],
        X_4h[bt_mask],
        Ctx[bt_mask],
        y[bt_mask],
    )
    dates_bt = dates[bt_mask]
    rets_bt = fwd_rets[bt_mask]

    ctx_dim = int(Ctx.shape[1])
    probe_model = DualStreamJBXResNet(
        in_channels=3,
        channels_1h=channels_1h,
        channels_4h=channels_4h,
        feat_dim_1h=feat_dim_1h,
        feat_dim_4h=feat_dim_4h,
        ctx_dim=ctx_dim,
        dropout_p=dropout_p,
        dropout_4h_p=dropout_4h_p,
    )
    total_params, params_1h, params_4h = probe_model.count_parameters()
    del probe_model

    print(
        f"\n[计算设备] {device} ({backend_ctx['hw_name']}) | {backend_ctx['accel_summary']}\n"
        f"[双流集成] {len(seeds)} 个 DualStreamJBXResNet (JST断层+破位FiLM) | "
        f"单模型总参数={total_params:,} (1H={params_1h:,}, 4H={params_4h:,}) | "
        f"每模型 {epochs} Epochs | BatchSize={batch_size}",
        flush=True,
    )
    print(
        f"[训练样本] {dates_train.min()} 至 {dates_train.max()} | 共 {len(X1_train)} 个样本\n"
        f"[回测样本] {dates_bt.min()} 至 {dates_bt.max()} | 共 {len(X1_bt)} 个纯样本外回测样本",
        flush=True,
    )

    X1_tr_dev = torch.from_numpy(X1_train).to(device, non_blocking=is_cuda)
    X4_tr_dev = torch.from_numpy(X4_train).to(device, non_blocking=is_cuda)
    Ctx_tr_dev = torch.from_numpy(Ctx_train).to(device, non_blocking=is_cuda)
    W_tr_dev = torch.from_numpy(W_train).to(device, non_blocking=is_cuda)
    y_tr_dev = torch.from_numpy(y_train).to(device, non_blocking=is_cuda)

    X1_bt_dev = torch.from_numpy(X1_bt).to(device, non_blocking=is_cuda)
    X4_bt_dev = torch.from_numpy(X4_bt).to(device, non_blocking=is_cuda)
    Ctx_bt_dev = torch.from_numpy(Ctx_bt).to(device, non_blocking=is_cuda)

    if use_channels_last:
        X1_tr_dev = X1_tr_dev.to(memory_format=torch.channels_last)
        X4_tr_dev = X4_tr_dev.to(memory_format=torch.channels_last)
        X1_bt_dev = X1_bt_dev.to(memory_format=torch.channels_last)
        X4_bt_dev = X4_bt_dev.to(memory_format=torch.channels_last)

    probs_ensemble_64 = np.zeros(len(X1_bt), dtype=np.float64)
    feats_ensemble_64 = np.zeros((len(X1_bt), feat_dim_1h), dtype=np.float64)
    models: list[DualStreamJBXResNet] = []

    n_train = X1_tr_dev.shape[0]
    total_models = len(seeds)
    total_epochs_all = total_models * epochs
    total_batches_per_epoch = (n_train + batch_size - 1) // batch_size
    t_global_start = time.perf_counter()

    def _fmt_duration(sec: float) -> str:
        sec = max(0, int(round(sec)))
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m:02d}m{s:02d}s"

    for idx, seed in enumerate(seeds, start=1):
        t_model_start = time.perf_counter()
        print(
            f"\n>>> 开始训练双流模型 [{idx}/{total_models}] (Seed={seed}) | 每轮 {total_batches_per_epoch} Batches",
            flush=True,
        )
        set_seed(seed)
        raw_model = DualStreamJBXResNet(
            in_channels=3,
            channels_1h=channels_1h,
            channels_4h=channels_4h,
            feat_dim_1h=feat_dim_1h,
            feat_dim_4h=feat_dim_4h,
            ctx_dim=ctx_dim,
            dropout_p=dropout_p,
            dropout_4h_p=dropout_4h_p,
        ).to(device)
        if use_channels_last:
            raw_model = raw_model.to(memory_format=torch.channels_last)

        ema = ModelEMA(raw_model, decay=ema_decay)

        train_model = raw_model
        if is_cuda and use_torch_compile and hasattr(torch, "compile"):
            try:
                train_model = torch.compile(raw_model, mode="default", dynamic=True)
            except Exception as e:
                print(f"    [提示] torch.compile 回退至标准 Eager 模式: {e}", flush=True)
                train_model = raw_model

        g_cpu = torch.Generator()
        g_cpu.manual_seed(seed)

        optimizer = build_dual_stream_optimizer(
            raw_model, lr=lr, weight_decay=weight_decay, fused=is_cuda
        )
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
        )
        criterion = nn.BCEWithLogitsLoss(reduction="none")

        final_loss = 0.0
        for epoch in range(1, epochs + 1):
            t_ep_start = time.perf_counter()
            train_model.train()
            running_loss_dev = torch.zeros((), device=device, dtype=torch.float32)

            perm = torch.randperm(n_train, generator=g_cpu)
            if is_cuda:
                perm = perm.to(device, non_blocking=True)

            for start in range(0, n_train, batch_size):
                batch_ids = perm[start : start + batch_size]
                bx1 = X1_tr_dev.index_select(0, batch_ids)
                bx4 = apply_left_history_cutout(X4_tr_dev.index_select(0, batch_ids), p=0.5)
                bctx = Ctx_tr_dev.index_select(0, batch_ids)
                bw = W_tr_dev.index_select(0, batch_ids)
                by = y_tr_dev.index_select(0, batch_ids)
                by_smooth = by * (1.0 - label_smoothing) + 0.5 * label_smoothing

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits = train_model(bx1, bx4, bctx)
                    loss_vec = criterion(logits.float(), by_smooth)
                    loss = (loss_vec * bw).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                optimizer.step()
                ema.update(raw_model)

                running_loss_dev += loss.detach() * by.shape[0]

            scheduler.step()
            final_loss = float(running_loss_dev.item()) / max(1, n_train)

            if is_cuda:
                torch.cuda.synchronize()
            ep_sec = time.perf_counter() - t_ep_start
            total_elapsed = time.perf_counter() - t_global_start
            done_epochs = (idx - 1) * epochs + epoch
            eta_sec = (total_elapsed / done_epochs) * (total_epochs_all - done_epochs)
            cur_lr = optimizer.param_groups[0]["lr"]

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(
                    f"  [Model {idx}/{total_models} | Epoch {epoch:2d}/{epochs}] "
                    f"进度: {done_epochs:3d}/{total_epochs_all} ({done_epochs/total_epochs_all:5.1%}) | "
                    f"TrainLoss={final_loss:.5f} | LR={cur_lr:.2e} | "
                    f"单轮={ep_sec:.2f}s | 已耗时={_fmt_duration(total_elapsed)} | 预计剩余={_fmt_duration(eta_sec)}",
                    flush=True,
                )

        eval_model = ema.ema_model.to(device).eval()
        with torch.inference_mode(), torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            probs_list, feats_list, gamma_list = [], [], []
            for start in range(0, X1_bt_dev.shape[0], infer_batch_size):
                bx1 = X1_bt_dev[start : start + infer_batch_size]
                bx4 = X4_bt_dev[start : start + infer_batch_size]
                bctx = Ctx_bt_dev[start : start + infer_batch_size]
                z_mod, gamma = eval_model.extract_features(bx1, bx4, bctx)
                logits_eval = eval_model.classifier(z_mod).squeeze(-1)
                probs_list.append(torch.sigmoid(logits_eval.float()).cpu().numpy().astype(np.float64))
                feats_list.append(z_mod.float().cpu().numpy().astype(np.float64))
                gamma_list.append(gamma.float().cpu().numpy())

            probs_np = np.concatenate(probs_list, axis=0)
            feats_np = np.concatenate(feats_list, axis=0)
            gamma_np = np.concatenate(gamma_list, axis=0)

        gamma_mean, gamma_std = float(gamma_np.mean()), float(gamma_np.std())
        probs_ensemble_64 += probs_np / len(seeds)
        feats_ensemble_64 += feats_np / len(seeds)

        cpu_model = eval_model.cpu().to(memory_format=torch.contiguous_format)
        models.append(cpu_model)

        del train_model, raw_model, optimizer, ema, eval_model
        if is_cuda and use_torch_compile and hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        model_elapsed = time.perf_counter() - t_model_start
        print(
            f"  -> 模型 [{idx}/{total_models}] (Seed={seed}) 完成 | "
            f"末轮 Loss={final_loss:.5f} | FiLM_gamma={gamma_mean:.3f}±{gamma_std:.3f} | 耗时={_fmt_duration(model_elapsed)}",
            flush=True,
        )

    del X1_tr_dev, X4_tr_dev, Ctx_tr_dev, W_tr_dev, y_tr_dev, X1_bt_dev, X4_bt_dev, Ctx_bt_dev
    if is_cuda:
        torch.cuda.empty_cache()

    bt_df = pd.DataFrame(
        {
            "Actual_Up": y_bt,
            "Fwd_Ret": rets_bt,
            "Pred_Prob_Up": probs_ensemble_64.astype(np.float32),
        },
        index=dates_bt,
    )

    train_meta = {
        "model_type": "DualStreamJBXResNet_JST_RegimeVeto",
        "trained_on_device": f"{device} ({backend_ctx['hw_name']})",
        "in_channels": 3,
        "img_height": int(X_1h.shape[2]),
        "channels_1h": list(channels_1h),
        "channels_4h": list(channels_4h),
        "feat_dim_1h": int(feat_dim_1h),
        "feat_dim_4h": int(feat_dim_4h),
        "ctx_dim": ctx_dim,
        "single_model_params": int(total_params),
        "params_1h": int(params_1h),
        "params_4h": int(params_4h),
        "num_ensemble_models": len(seeds),
        "train_start": str(dates_train.min()),
        "train_end": str(dates_train.max()),
        "train_samples": int(len(X1_train)),
        "backtest_start": str(dates_bt.min()),
        "backtest_end": str(dates_bt.max()),
        "backtest_samples": int(len(X1_bt)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout_p": dropout_p,
        "dropout_4h_p": dropout_4h_p,
        "label_smoothing": label_smoothing,
        "ema_decay": ema_decay,
    }
    return bt_df, feats_ensemble_64.astype(np.float32), models, train_meta


# ==============================================================================
# 7. 跨时段断层高门槛 + 趋势破位熔断 + 并发敞口上限风控引擎
# ==============================================================================
def apply_execution_risk_gate(
    raw_1h: pd.DataFrame,
    bt_df: pd.DataFrame,
    horizon: int = 8,
    use_quantile: bool = False,
    bull_param: float = 0.80,
    bear_param: float = 0.20,
    neutral_line: float = 0.50,
    cross_boundary_penalty: float = 0.08,
    enable_regime_veto: bool = True,
    max_concurrent_positions: int = 2,
    pip_multiplier: float | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """
    三层实战执行风控门控：
    1) 跨 JST 08:00 / 17:00 断层动态提高入场门槛（默认 +0.08，即 0.88 / 0.12）
    2) 趋势破位硬熔断（Regime Veto）：均线空头加速 / 跌破5日新低 / 8H急跌超60点时禁止逆势抄底
    3) 单向最大并发持仓上限（默认 2 笔）：杜绝单边行情下逐小时无限叠加敞口
    """
    pip_mult = infer_pip_multiplier(raw_1h, override=pip_multiplier)
    regime_df = compute_regime_and_session_table(raw_1h, pip_mult=pip_mult, horizon=horizon)

    price_ref = pd.DataFrame(index=raw_1h.index)
    price_ref["Entry_Price"] = raw_1h["Close"]
    price_ref["Exit_Time"] = raw_1h.index.to_series().shift(-horizon)
    price_ref["Exit_Price"] = raw_1h["Close"].shift(-horizon)

    df = bt_df.join(price_ref, how="left").join(regime_df, how="left").copy()

    base_bull_th, base_bear_th, bull_desc, bear_desc = resolve_signal_thresholds(
        df["Pred_Prob_Up"],
        use_quantile=use_quantile,
        bull_param=bull_param,
        bear_param=bear_param,
        neutral_line=neutral_line,
    )

    is_cross_fault = (df["Will_Cross_JST08"] > 0.5) | (df["Will_Cross_JST17"] > 0.5)
    eff_bull_th = np.where(is_cross_fault, min(0.96, base_bull_th + cross_boundary_penalty), base_bull_th)
    eff_bear_th = np.where(is_cross_fault, max(0.04, base_bear_th - cross_boundary_penalty), base_bear_th)

    raw_bull = (df["Pred_Prob_Up"] >= eff_bull_th) & (df["Pred_Prob_Up"] > neutral_line)
    raw_bear = (df["Pred_Prob_Up"] <= eff_bear_th) & (df["Pred_Prob_Up"] < neutral_line)

    if enable_regime_veto:
        veto_long = (
            ((df["Entry_Price"] < df["MA72_1H"]) & (df["MA72_Slope_Pips"] < -15.0))
            | (df["Entry_Price"] < df["Low_120H"])
            | (df["Ret_8H_Pips"] < -60.0)
        )
        veto_short = (
            ((df["Entry_Price"] > df["MA72_1H"]) & (df["MA72_Slope_Pips"] > 15.0))
            | (df["Entry_Price"] > df["High_120H"])
            | (df["Ret_8H_Pips"] > 60.0)
        )
        raw_bull = raw_bull & (~veto_long)
        raw_bear = raw_bear & (~veto_short)

    # 并发持仓上限过滤（按时间顺序模拟实盘持仓槽位）
    active_long_exits: list[pd.Timestamp] = []
    active_short_exits: list[pd.Timestamp] = []
    final_bull = np.zeros(len(df), dtype=bool)
    final_bear = np.zeros(len(df), dtype=bool)

    for i, (ts, row) in enumerate(df.iterrows()):
        active_long_exits = [et for et in active_long_exits if et > ts]
        active_short_exits = [et for et in active_short_exits if et > ts]
        exit_t = row["Exit_Time"]
        if pd.isna(exit_t):
            continue

        if raw_bull.iloc[i] and len(active_long_exits) < max_concurrent_positions:
            final_bull[i] = True
            active_long_exits.append(exit_t)
        elif raw_bear.iloc[i] and len(active_short_exits) < max_concurrent_positions:
            final_bear[i] = True
            active_short_exits.append(exit_t)

    df["Final_Long"] = final_bull
    df["Final_Short"] = final_bear
    df["Is_Cross_Fault"] = is_cross_fault

    ext_bull_desc = f"{bull_desc} (跨JST断层 +{cross_boundary_penalty:.2f} | 破位熔断={'ON' if enable_regime_veto else 'OFF'} | 并发上限={max_concurrent_positions})"
    ext_bear_desc = f"{bear_desc} (跨JST断层 -{cross_boundary_penalty:.2f} | 破位熔断={'ON' if enable_regime_veto else 'OFF'} | 并发上限={max_concurrent_positions})"
    return df, ext_bull_desc, ext_bear_desc


def export_and_print_signal_details(
    gated_df: pd.DataFrame,
    bull_desc: str,
    bear_desc: str,
    spread_pips: float = 0.2,
    pip_multiplier: float = 100.0,
    csv_path: str = "jbx_1h4h_jst_signal_details.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(gated_df) == 0:
        print("\n回测集为空，跳过信号明细导出。")
        return pd.DataFrame(), pd.DataFrame()

    def _build_side_ledger(sub_df: pd.DataFrame, direction: int, label: str) -> pd.DataFrame:
        if len(sub_df) == 0:
            return pd.DataFrame()
        out = pd.DataFrame(index=sub_df.index)
        out.index.name = "Trigger_Time"
        out["JST时间"] = (sub_df.index + pd.Timedelta(hours=9)).strftime("%Y-%m-%d %H:%M")
        out["跨JST断层"] = np.where(sub_df["Is_Cross_Fault"], "是", "否")
        out["方向"] = label
        out["上涨概率"] = sub_df["Pred_Prob_Up"].round(4)
        out["触发入场价"] = sub_df["Entry_Price"].round(5)
        out["平仓时间"] = sub_df["Exit_Time"]
        out["平仓价"] = sub_df["Exit_Price"].round(5)
        out["毛收益(pips)"] = ((sub_df["Exit_Price"] - sub_df["Entry_Price"]) * pip_multiplier * direction).round(2)
        out["净收益(pips)"] = (out["毛收益(pips)"] - spread_pips).round(2)
        out["结果"] = np.where(out["净收益(pips)"] > 0, "盈利", "亏损")
        out["同向累计净点"] = out["净收益(pips)"].cumsum().round(2)
        return out

    bull_df = _build_side_ledger(gated_df[gated_df["Final_Long"]], direction=1, label="看多(LONG)")
    bear_df = _build_side_ledger(gated_df[gated_df["Final_Short"]], direction=-1, label="看空(SHORT)")

    print("\n" + "=" * 110)
    print(f"【看多信号逐笔明细】 {bull_desc} | 共 {len(bull_df)} 笔 | 点差: {spread_pips} pips")
    print("=" * 110)
    print(bull_df.to_string() if len(bull_df) > 0 else "无满足条件的看多记录。")

    print("\n" + "=" * 110)
    print(f"【看空信号逐笔明细】 {bear_desc} | 共 {len(bear_df)} 笔 | 点差: {spread_pips} pips")
    print("=" * 110)
    print(bear_df.to_string() if len(bear_df) > 0 else "无满足条件的看空记录。")

    all_signals = pd.concat([bull_df, bear_df]).sort_index()
    if len(all_signals) > 0:
        all_signals["双边累计净点"] = all_signals["净收益(pips)"].cumsum().round(2)
        all_signals.to_csv(csv_path, encoding="utf-8-sig")
        print(
            f"\n>>> 风控增强版信号明细表已导出至: {csv_path} | "
            f"总笔数={len(all_signals)} | 累计净收益={all_signals['双边累计净点'].iloc[-1]:.2f} pips | "
            f"最大回撤谷底={all_signals['双边累计净点'].min():.2f} pips",
            flush=True,
        )
    else:
        print("\n>>> 当前回测区间无触发信号，未生成交易明细文件。")

    return bull_df, bear_df


def save_dual_jbx_ensemble(
    models: list[DualStreamJBXResNet],
    save_path: str = "JBX_USDJPY_1h4h_jst_dual.pt",
    window_size_1h: int = 72,
    window_size_4h: int = 72,
    ma_window_1h: int = 24,
    ma_window_4h: int = 18,
    horizon: int = 8,
    anchor_offset_hours: int = 3,
    jst_offset_hours: int = 9,
    train_meta: dict | None = None,
) -> None:
    config = {
        "window_size_1h": window_size_1h,
        "window_size_4h": window_size_4h,
        "ma_window_1h": ma_window_1h,
        "ma_window_4h": ma_window_4h,
        "horizon": horizon,
        "anchor_offset_hours": anchor_offset_hours,
        "jst_offset_hours": jst_offset_hours,
        "channels_1h": list(models[0].channels_1h) if len(models) > 0 else [20, 40, 80, 112],
        "channels_4h": list(models[0].channels_4h) if len(models) > 0 else [12, 24, 48, 64],
        "feat_dim_1h": models[0].feat_dim if len(models) > 0 else 96,
        "feat_dim_4h": models[0].feat_dim_4h if len(models) > 0 else 48,
        "ctx_dim": models[0].ctx_dim if len(models) > 0 else 9,
    }
    if train_meta:
        config.update(train_meta)

    checkpoint = {
        "num_models": len(models),
        "config": config,
        "state_dicts": [m.state_dict() for m in models],
    }
    torch.save(checkpoint, save_path)
    print(f"JST跨时段断层双流模型已保存至硬盘: {save_path}", flush=True)


# ==============================================================================
# 8. 主程序入口
# ==============================================================================
if __name__ == "__main__":
    backend_ctx = setup_compute_backend(HARDWARE_CONFIG)

    raw_1h = load_hourly_fx_csv(r"USDJPY1H.csv")
    pip_mult = infer_pip_multiplier(raw_1h)
    print(
        f"加载小时级数据: {raw_1h.index.min()} 至 {raw_1h.index.max()} | "
        f"共 {len(raw_1h)} 根K线 | 自动识别点值乘数={pip_mult:.0f}",
        flush=True,
    )

    # 1. 构建 JST 对齐双流张量 + 9 维跨时段/破位状态向量 + 非对称样本权重
    X_1h, X_4h, Ctx_arr, Sample_W, y_labels, valid_times, exit_times, fwd_rets = build_dual_scale_dataset(
        df=raw_1h,
        window_size_1h=72,
        window_size_4h=72,
        horizon=8,
        ma_window_1h=24,
        ma_window_4h=18,
        min_move_pips=10.0,
        img_height=128,
        anchor_offset_hours=3,  # UTC 03/07/11/15/19/23 -> JST 00/04/08/12/16/20 严格对齐
        jst_offset_hours=9,
        pip_multiplier=pip_mult,
    )

    # 2. 训练至 8 月 31 日结束，回测自 9 月 1 日开始
    TRAIN_END_DATE = "2026-08-31 23:59:59"
    BACKTEST_START_DATE = "2026-09-01 00:00:00"

    bt_df, bt_vectors, models, train_meta = train_and_backtest_dual_ensemble(
        X_1h=X_1h,
        X_4h=X_4h,
        Ctx=Ctx_arr,
        sample_weights=Sample_W,
        y=y_labels,
        dates=valid_times,
        exit_dates=exit_times,
        fwd_rets=fwd_rets,
        backend_ctx=backend_ctx,
        train_end=TRAIN_END_DATE,
        backtest_start=BACKTEST_START_DATE,
        seeds=(101, 202, 303, 404, 505, 606, 707, 808),
        channels_1h=(20, 40, 80, 112),
        channels_4h=(12, 24, 48, 64),
        feat_dim_1h=96,
        feat_dim_4h=48,
        epochs=35,
        warmup_epochs=4,
        lr=5e-4,
        weight_decay=1e-2,
        dropout_p=0.40,
        dropout_4h_p=0.45,
        label_smoothing=0.05,
        ema_decay=0.992,
    )

    # 3. 执行风控门控（跨断层动态高门槛 + 破位熔断 + 并发上限 2 笔）
    USE_QUANTILE = False
    BULL_PROB_TH = 0.80
    BEAR_PROB_TH = 0.20
    NEUTRAL_LINE = 0.50
    CROSS_BOUNDARY_PENALTY = 0.08
    ENABLE_REGIME_VETO = True
    MAX_CONCURRENT_POS = 2

    gated_df, bull_desc, bear_desc = apply_execution_risk_gate(
        raw_1h=raw_1h,
        bt_df=bt_df,
        horizon=8,
        use_quantile=USE_QUANTILE,
        bull_param=BULL_PROB_TH,
        bear_param=BEAR_PROB_TH,
        neutral_line=NEUTRAL_LINE,
        cross_boundary_penalty=CROSS_BOUNDARY_PENALTY,
        enable_regime_veto=ENABLE_REGIME_VETO,
        max_concurrent_positions=MAX_CONCURRENT_POS,
        pip_multiplier=pip_mult,
    )

    # 4. 专项诊断 09-01 ~ 09-11 暴跌期与全周期表现
    bull_details, bear_details = export_and_print_signal_details(
        gated_df=gated_df,
        bull_desc=bull_desc,
        bear_desc=bear_desc,
        spread_pips=0.2,
        pip_multiplier=pip_mult,
        csv_path="jbx_1h4h_jst_signal_details.csv",
    )

    # 5. 保存权重与风控配置
    train_meta.update({
        "pip_multiplier": pip_mult,
        "use_quantile": USE_QUANTILE,
        "bull_prob_th": BULL_PROB_TH,
        "bear_prob_th": BEAR_PROB_TH,
        "neutral_line": NEUTRAL_LINE,
        "cross_boundary_penalty": CROSS_BOUNDARY_PENALTY,
        "enable_regime_veto": ENABLE_REGIME_VETO,
        "max_concurrent_positions": MAX_CONCURRENT_POS,
    })
    save_dual_jbx_ensemble(
        models=models,
        save_path=r"JBX_USDJPY_1h4h_jst_dual_20261204.pt",
        window_size_1h=72,
        window_size_4h=72,
        ma_window_1h=24,
        ma_window_4h=18,
        horizon=8,
        anchor_offset_hours=3,
        jst_offset_hours=9,
        train_meta=train_meta,
    )