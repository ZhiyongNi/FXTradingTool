import os
import platform
import subprocess
import sys

# ==============================================================================
# 0. 计算硬件切换总控台（RTX 3080 Ti CUDA / Intel CPU 一键切换）
#    只需修改下方 HARDWARE_CONFIG 中的配置参数即可在 GPU 与 Intel CPU 之间无缝切换
# ==============================================================================
HARDWARE_CONFIG = {
    # [核心切换开关] 运行设备模式:
    #   "auto" -> 优先使用 NVIDIA RTX 3080 Ti CUDA；若当前机器无可用 NVIDIA 显卡，自动切换至 Intel CPU
    #   "cuda" -> 强制使用 NVIDIA RTX 3080 Ti CUDA（无可用显卡时直接报错提醒）
    #   "cpu"  -> 强制使用 Intel CPU（即使机器插有独立显卡也强制走纯 CPU，适合办公机/笔记本或对比验证）
    "device_mode": "cpu",

    # ---------------- NVIDIA RTX 3080 Ti (Ampere GA102) 专属配置 ----------------
    "cuda_device_id": 0,              # GPU 卡号（单卡默认 0）
    "cuda_use_tf32": True,            # 开启 Ampere TensorFloat-32 矩阵加速
    "cuda_use_bf16_amp": True,        # 开启 RTX 3080 Ti bfloat16 混合精度训练
    "cuda_use_channels_last": True,   # NHWC 内存排布加速 Tensor Core 卷积
    "cuda_use_torch_compile": True,   # 开启 torch.compile 算子融合（首次编译约十余秒，后续极快）
    "cuda_batch_size": 64,            # GPU 训练批大小
    "cuda_infer_batch_size": 256,     # GPU 推理批大小

    # ---------------- Intel CPU (oneDNN / AVX2 / AVX-512 / AMX) 专属配置 ----------------
    "cpu_num_threads": 0,             # 0 = 自动设为物理核心数（推荐，避免超线程争抢）；也可手动指定如 8 / 12 / 16
    "cpu_use_onednn": True,           # 启用 Intel oneDNN (MKL-DNN) 卷积/线性层底层指令集加速
    "cpu_use_bf16_amp": False,        # Intel CPU bfloat16 混合精度（12/13/14代酷睿或至强可设 True；老款 CPU 设 False 走 FP32 最稳）
    "cpu_use_channels_last": True,    # CPU oneDNN 对 NHWC 排布同样具备更高缓存命中率
    "cpu_batch_size": 64,             # CPU 训练批大小（常规内存用 64；轻薄本可改为 32）
    "cpu_infer_batch_size": 128,      # CPU 推理批大小
    "cpu_seeds_override": None,       # None = 与 GPU 保持完全一致的 8 模型集成；若纯 CPU 想减半耗时可改为 (101, 202, 303, 404)
}


def _detect_physical_cores() -> int:
    """自动检测当前机器的 CPU 物理核心数（避免超线程逻辑核导致的 OpenMP 争抢）"""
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
    """获取直观的 Intel / x86 CPU 型号名称"""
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
    proc = platform.processor() or platform.machine() or "Intel/x86_64 CPU"
    return proc


def _init_runtime_env_before_torch(hw_cfg: dict) -> int:
    """必须在 import torch 之前配置环境变量，确保 OpenMP 线程池与 CUDA 显存分配器生效"""
    mode = str(hw_cfg.get("device_mode", "auto")).lower().strip()
    if mode == "cpu":
        # 强制 CPU 模式下屏蔽 CUDA 初始化，节省显存与驱动加载时间
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    req_threads = int(hw_cfg.get("cpu_num_threads", 0))
    n_threads = req_threads if req_threads > 0 else _detect_physical_cores()

    os.environ.setdefault("OMP_NUM_THREADS", str(n_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(n_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n_threads))
    os.environ.setdefault("KMP_BLOCKTIME", "1")
    os.environ.setdefault("KMP_AFFINITY", "granularity=fine,compact,1,0")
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

# 屏蔽 PyTorch 2.5 SequentialLR 内部调用子调度器产生的无害弃用警告
warnings.filterwarnings(
    "ignore",
    message=r"The epoch parameter in `scheduler\.step\(\)` was not necessary",
    category=UserWarning,
)


# ==============================================================================
# 1. 计算后端解析与硬件加速初始化（统一管理 RTX 3080 Ti CUDA 与 Intel CPU）
# ==============================================================================
def setup_compute_backend(hw_cfg: dict) -> dict:
    """
    根据 HARDWARE_CONFIG 解析最终运行设备，并配置对应硬件的底层加速参数。
    返回统一的执行上下文字典，供训练与推理阶段直接调用。
    """
    mode = str(hw_cfg.get("device_mode", "auto")).lower().strip()
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"不支持的 device_mode='{mode}'，请设置为 'auto'、'cuda' 或 'cpu'。")

    cuda_avail = torch.cuda.is_available()
    if mode == "cuda":
        if not cuda_avail:
            raise RuntimeError(
                "HARDWARE_CONFIG['device_mode'] 已设为 'cuda'，但当前环境未检测到可用 NVIDIA CUDA GPU。"
                "如需在 Intel CPU 上运行，请将 device_mode 改为 'cpu' 或 'auto'。"
            )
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
        use_torch_compile = bool(hw_cfg.get("cuda_use_torch_compile", True))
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
        use_torch_compile = False  # Intel CPU 直接走 oneDNN Eager，避免编译器依赖与冷启动开销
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
    """自动识别点值乘数：日元盘（价格 > 20）为 100.0，四位小数盘为 10000.0"""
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
    """
    统一解析看多/看空触发门槛：
    - use_quantile=False（默认）：绝对概率阈值（>= 0.80 做多，<= 0.20 做空），达不到则空仓
    - use_quantile=True：分位数 + 中性线双门槛
    """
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
        bull_desc = f"绝对概率硬门槛 -> >= {bull_th:.4f}"
        bear_desc = f"绝对概率硬门槛 -> <= {bear_th:.4f}"
    return bull_th, bear_th, bull_desc, bear_desc


# ==============================================================================
# 2. 小时级 CSV 专用加载器（兼容 YYYY-MM-DD HH:MM:SS 格式与中英文表头）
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
# 3. 高分辨率三通道亚像素渲染器：(3, 128, 3*L)
# ==============================================================================
def render_precision_jbx_image(
    ohlc_window: np.ndarray,
    ma_fast: np.ndarray,
    ma_mid: np.ndarray,
    ma_slow: np.ndarray,
    act_window: np.ndarray,
    hours_window: np.ndarray,
    img_height: int = 128,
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

    return img


# ==============================================================================
# 4. 构建小时级高精度数据集（修正 USDJPY 点数单位 + 磁盘缓存）
# ==============================================================================
def build_hourly_dataset(
    df: pd.DataFrame,
    window_size: int = 72,
    horizon: int = 8,
    ma_window: int = 24,
    min_move_pips: float = 10.0,
    max_gap_hours: float = 12.0,
    img_height: int = 128,
    pip_multiplier: float | None = None,
    cache_dir: str = ".tensor_cache",
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex, np.ndarray]:
    pip_mult = infer_pip_multiplier(df, override=pip_multiplier)
    sig_raw = (
        f"compact_jbx_{len(df)}_{df.index.min()}_{df.index.max()}_{df['Close'].iloc[-1]}_"
        f"{window_size}_{horizon}_{ma_window}_{min_move_pips}_{max_gap_hours}_{img_height}_{pip_mult}"
    )
    cache_key = hashlib.md5(sig_raw.encode("utf-8")).hexdigest()[:12]
    cache_path = Path(cache_dir) / f"jbx_tensors_{cache_key}.npz"

    if cache_path.exists():
        t0 = time.perf_counter()
        cached = np.load(cache_path, allow_pickle=True)
        X_arr = cached["X"]
        y_arr = cached["y"]
        dt_idx = pd.to_datetime(cached["valid_times"])
        exit_idx = pd.to_datetime(cached["exit_times"])
        ret_arr = cached["fwd_rets"]
        print(
            f"[张量缓存命中] 直接秒读预处理图像张量 ({cache_path.name}) | "
            f"点值乘数={pip_mult:.0f} | 耗时={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
        return X_arr, y_arr, dt_idx, exit_idx, ret_arr

    t0 = time.perf_counter()
    data = df.sort_index().copy()
    data["MA_Fast"] = data["Close"].rolling(window=max(4, ma_window // 3), min_periods=1).mean()
    data["MA_Mid"] = data["Close"].rolling(window=ma_window, min_periods=1).mean()
    data["MA_Slow"] = data["Close"].rolling(window=ma_window * 2, min_periods=1).mean()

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

    ohlc_all = data[["Open", "High", "Low", "Close"]].values
    ma_fast_all = data["MA_Fast"].values
    ma_mid_all = data["MA_Mid"].values
    ma_slow_all = data["MA_Slow"].values
    act_all = data["Activity"].values
    hours_all = data.index.hour.values + data.index.minute.values / 60.0
    fwd_pips_all = data["Fwd_Pips"].values
    fwd_ret_all = data["Fwd_Ret"].values
    span_hours_all = data["Horizon_Hours"].values
    times_all = data.index
    exit_times_all = data["Exit_Time"].values

    X_list, y_list, dt_list, exit_dt_list, ret_list = [], [], [], [], []
    for t in range(window_size - 1, len(data) - horizon):
        pips = fwd_pips_all[t]
        span_h = span_hours_all[t]
        if np.isnan(pips) or np.isnan(span_h):
            continue
        if span_h > horizon + max_gap_hours:
            continue
        if abs(pips) < min_move_pips:
            continue

        start_idx = t - window_size + 1
        end_idx = t + 1
        img = render_precision_jbx_image(
            ohlc_window=ohlc_all[start_idx:end_idx],
            ma_fast=ma_fast_all[start_idx:end_idx],
            ma_mid=ma_mid_all[start_idx:end_idx],
            ma_slow=ma_slow_all[start_idx:end_idx],
            act_window=act_all[start_idx:end_idx],
            hours_window=hours_all[start_idx:end_idx],
            img_height=img_height,
        )
        X_list.append(img)
        y_list.append(1.0 if pips > 0.0 else 0.0)
        dt_list.append(times_all[t])
        exit_dt_list.append(exit_times_all[t])
        ret_list.append(fwd_ret_all[t])

    X_arr = np.asarray(X_list, dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.float32)
    dt_idx = pd.DatetimeIndex(dt_list)
    exit_idx = pd.DatetimeIndex(exit_dt_list)
    ret_arr = np.asarray(ret_list, dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        X=X_arr,
        y=y_arr,
        valid_times=dt_idx.astype(str).to_numpy(),
        exit_times=exit_idx.astype(str).to_numpy(),
        fwd_rets=ret_arr,
    )
    print(
        f"[张量渲染并缓存] 点值乘数={pip_mult:.0f} | 渲染耗时={time.perf_counter()-t0:.2f}s | 已缓存至 {cache_path}",
        flush=True,
    )
    return X_arr, y_arr, dt_idx, exit_idx, ret_arr


# ==============================================================================
# 5. 紧凑版残差注意力网络（单模型 57.7 万参数，CUDA 与 Intel CPU 通用）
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


class PrecisionJBXResNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, int, int, int] = (20, 40, 80, 112),
        feat_dim: int = 96,
        dropout_p: float = 0.40,
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.channels = tuple(channels)
        self.feat_dim = int(feat_dim)

        self.stage1 = ResConvBlock(in_channels, c1, pool_size=(2, 1))
        self.stage2 = ResConvBlock(c1, c2, pool_size=(2, 2))
        self.stage3 = ResConvBlock(c2, c3, pool_size=(2, 2))
        self.stage4 = ResConvBlock(c3, c4, pool_size=(2, 2))

        self.global_pool = nn.AdaptiveAvgPool2d((2, 6))
        self.recent_pool = nn.AdaptiveAvgPool2d((2, 2))

        in_linear = c4 * (2 * 6 + 2 * 2)
        self.feature_proj = nn.Sequential(
            nn.Dropout(p=dropout_p * 0.5),
            nn.Linear(in_linear, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
        )
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(feat_dim, 1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        g_feat = self.global_pool(f).flatten(1)
        recent_cols = min(3, f.shape[-1])
        r_feat = self.recent_pool(f[:, :, :, -recent_cols:]).flatten(1)
        return self.feature_proj(torch.cat([g_feat, r_feat], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_t = self.extract_features(x)
        return self.classifier(self.dropout(v_t)).squeeze(-1)


class ModelEMA:
    """参数指数移动平均（EMA）：平滑末期梯度噪声，提升概率输出收敛精度"""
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


# ==============================================================================
# 6. 自适应硬件深度集成训练与回测（无缝支持 RTX 3080 Ti CUDA 与 Intel CPU）
# ==============================================================================
def train_and_backtest_hourly_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    exit_dates: pd.DatetimeIndex,
    fwd_rets: np.ndarray,
    backend_ctx: dict,
    train_end: str | pd.Timestamp = "2026-08-31 23:59:59",
    backtest_start: str | pd.Timestamp = "2026-09-01 00:00:00",
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808),
    channels: tuple[int, int, int, int] = (20, 40, 80, 112),
    feat_dim: int = 96,
    epochs: int = 35,
    warmup_epochs: int = 4,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    dropout_p: float = 0.40,
    label_smoothing: float = 0.05,
    ema_decay: float = 0.992,
) -> tuple[pd.DataFrame, np.ndarray, list[PrecisionJBXResNet], dict]:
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

    X_train, y_train = X[train_mask], y[train_mask]
    dates_train = dates[train_mask]

    X_bt, y_bt = X[bt_mask], y[bt_mask]
    dates_bt = dates[bt_mask]
    rets_bt = fwd_rets[bt_mask]

    probe_model = PrecisionJBXResNet(
        in_channels=3, channels=channels, feat_dim=feat_dim, dropout_p=dropout_p
    )
    single_params = probe_model.count_parameters()
    del probe_model

    print(
        f"\n[计算设备] {device} ({backend_ctx['hw_name']}) | {backend_ctx['accel_summary']}\n"
        f"[集成规模] {len(seeds)} 个紧凑版 PrecisionJBXResNet | "
        f"单模型参数={single_params:,} ({single_params/1e6:.2f}M) | 每模型 {epochs} Epochs | BatchSize={batch_size}",
        flush=True,
    )
    print(
        f"[优化参数] Channels={channels} | FeatDim={feat_dim} | LR={lr:.1e} | "
        f"WeightDecay={weight_decay:.1e} | Dropout={dropout_p} | LabelSmoothing={label_smoothing}",
        flush=True,
    )
    print(
        f"[训练样本] {dates_train.min()} 至 {dates_train.max()} | 共 {len(X_train)} 个样本 "
        f"(参数/样本比={single_params/max(1, len(X_train)):.0f})",
        flush=True,
    )
    print(
        f"[回测样本] {dates_bt.min()} 至 {dates_bt.max()} | 共 {len(X_bt)} 个纯样本外回测样本",
        flush=True,
    )

    X_tr_dev = torch.from_numpy(X_train).to(device, non_blocking=is_cuda)
    y_tr_dev = torch.from_numpy(y_train).to(device, non_blocking=is_cuda)
    X_bt_dev = torch.from_numpy(X_bt).to(device, non_blocking=is_cuda)

    if use_channels_last:
        X_tr_dev = X_tr_dev.to(memory_format=torch.channels_last)
        X_bt_dev = X_bt_dev.to(memory_format=torch.channels_last)

    probs_ensemble_64 = np.zeros(len(X_bt), dtype=np.float64)
    feats_ensemble_64 = np.zeros((len(X_bt), feat_dim), dtype=np.float64)
    models: list[PrecisionJBXResNet] = []

    n_train = X_tr_dev.shape[0]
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
            f"\n>>> 开始训练模型 [{idx}/{total_models}] (Seed={seed}) | 每轮 {total_batches_per_epoch} Batches",
            flush=True,
        )
        set_seed(seed)
        raw_model = PrecisionJBXResNet(
            in_channels=3,
            channels=channels,
            feat_dim=feat_dim,
            dropout_p=dropout_p,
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

        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            eps=1e-8,
            fused=is_cuda,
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
        criterion = nn.BCEWithLogitsLoss()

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
                bx = X_tr_dev.index_select(0, batch_ids)
                by = y_tr_dev.index_select(0, batch_ids)
                by_smooth = by * (1.0 - label_smoothing) + 0.5 * label_smoothing

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits = train_model(bx)
                    loss = criterion(logits.float(), by_smooth)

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
            probs_list = []
            feats_list = []
            for start in range(0, X_bt_dev.shape[0], infer_batch_size):
                bx = X_bt_dev[start : start + infer_batch_size]
                logits_eval = eval_model(bx)
                probs_list.append(torch.sigmoid(logits_eval.float()).cpu().numpy().astype(np.float64))
                feats_list.append(eval_model.extract_features(bx).float().cpu().numpy().astype(np.float64))
            probs_np = np.concatenate(probs_list, axis=0)
            feats_np = np.concatenate(feats_list, axis=0)

        probs_ensemble_64 += probs_np / len(seeds)
        feats_ensemble_64 += feats_np / len(seeds)

        # 统一转为标准 contiguous CPU 张量保存，确保 CUDA 与 Intel CPU 权重文件 100% 互通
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
            f"末轮 Loss={final_loss:.5f} | 耗时={_fmt_duration(model_elapsed)}",
            flush=True,
        )

    bt_df = pd.DataFrame(
        {
            "Actual_Up": y_bt,
            "Fwd_Ret": rets_bt,
            "Pred_Prob_Up": probs_ensemble_64.astype(np.float32),
        },
        index=dates_bt,
    )

    train_meta = {
        "model_type": "PrecisionJBXResNet_Hybrid",
        "trained_on_device": f"{device} ({backend_ctx['hw_name']})",
        "in_channels": 3,
        "img_height": int(X.shape[2]),
        "channels": list(channels),
        "feat_dim": int(feat_dim),
        "single_model_params": int(single_params),
        "num_ensemble_models": len(seeds),
        "train_start": str(dates_train.min()),
        "train_end": str(dates_train.max()),
        "train_samples": int(len(X_train)),
        "backtest_start": str(dates_bt.min()),
        "backtest_end": str(dates_bt.max()),
        "backtest_samples": int(len(X_bt)),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout_p": dropout_p,
        "label_smoothing": label_smoothing,
        "ema_decay": ema_decay,
    }
    return bt_df, feats_ensemble_64.astype(np.float32), models, train_meta


def export_and_print_signal_details(
    raw_1h: pd.DataFrame,
    bt_df: pd.DataFrame,
    horizon: int = 8,
    use_quantile: bool = False,
    bull_param: float = 0.80,
    bear_param: float = 0.20,
    neutral_line: float = 0.50,
    spread_pips: float = 0.2,
    pip_multiplier: float | None = None,
    csv_path: str = "jbx_1h_signal_details.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(bt_df) == 0:
        print("\n回测集为空，跳过信号明细导出。")
        return pd.DataFrame(), pd.DataFrame()

    pip_mult = infer_pip_multiplier(raw_1h, override=pip_multiplier)
    price_ref = pd.DataFrame(index=raw_1h.index)
    price_ref["Entry_Price"] = raw_1h["Close"]
    price_ref["Exit_Time"] = raw_1h.index.to_series().shift(-horizon)
    price_ref["Exit_Price"] = raw_1h["Close"].shift(-horizon)

    df = bt_df.join(price_ref, how="left").copy()

    bull_th, bear_th, bull_desc, bear_desc = resolve_signal_thresholds(
        df["Pred_Prob_Up"],
        use_quantile=use_quantile,
        bull_param=bull_param,
        bear_param=bear_param,
        neutral_line=neutral_line,
    )

    bull_mask = (df["Pred_Prob_Up"] >= bull_th) & (df["Pred_Prob_Up"] > neutral_line)
    bear_mask = (df["Pred_Prob_Up"] <= bear_th) & (df["Pred_Prob_Up"] < neutral_line)

    def _build_side_ledger(sub_df: pd.DataFrame, direction: int, label: str) -> pd.DataFrame:
        if len(sub_df) == 0:
            return pd.DataFrame()
        out = pd.DataFrame(index=sub_df.index)
        out.index.name = "Trigger_Time"
        out["方向"] = label
        out["上涨概率"] = sub_df["Pred_Prob_Up"].round(4)
        out["触发入场价"] = sub_df["Entry_Price"].round(5)
        out["平仓时间"] = sub_df["Exit_Time"]
        out["平仓价"] = sub_df["Exit_Price"].round(5)
        out["毛收益(pips)"] = ((sub_df["Exit_Price"] - sub_df["Entry_Price"]) * pip_mult * direction).round(2)
        out["净收益(pips)"] = (out["毛收益(pips)"] - spread_pips).round(2)
        out["结果"] = np.where(out["净收益(pips)"] > 0, "盈利", "亏损")
        out["同向累计净点"] = out["净收益(pips)"].cumsum().round(2)
        return out

    bull_df = _build_side_ledger(df[bull_mask], direction=1, label="看多(LONG)")
    bear_df = _build_side_ledger(df[bear_mask], direction=-1, label="看空(SHORT)")

    print("\n" + "=" * 100)
    print(f"【看多信号逐笔明细】 {bull_desc} | 共 {len(bull_df)} 笔 | 点差扣除: {spread_pips} pips (点值乘数={pip_mult:.0f})")
    print("=" * 100)
    print(bull_df.to_string() if len(bull_df) > 0 else "无满足概率阈值的看多记录（空仓观望）。")

    print("\n" + "=" * 100)
    print(f"【看空信号逐笔明细】 {bear_desc} | 共 {len(bear_df)} 笔 | 点差扣除: {spread_pips} pips (点值乘数={pip_mult:.0f})")
    print("=" * 100)
    print(bear_df.to_string() if len(bear_df) > 0 else "无满足概率阈值的看空记录（空仓观望）。")

    all_signals = pd.concat([bull_df, bear_df]).sort_index()
    if len(all_signals) > 0:
        all_signals["双边累计净点"] = all_signals["净收益(pips)"].cumsum().round(2)
        all_signals.to_csv(csv_path, encoding="utf-8-sig")
        print(f"\n>>> 信号逐笔明细表已导出至: {csv_path} (共 {len(all_signals)} 笔，可直接用 Excel 打开)")
    else:
        print("\n>>> 当前回测区间无任何触发阈值的多空信号，未生成交易明细文件。")

    return bull_df, bear_df


def save_jbx_ensemble(
    models: list[PrecisionJBXResNet],
    save_path: str = "jbx_1h_ensemble.pt",
    window_size: int = 72,
    ma_window: int = 24,
    horizon: int = 8,
    train_meta: dict | None = None,
) -> None:
    """将集成模型的全部 EMA 权重参数与配置保存到硬盘（CUDA/CPU 通用格式）"""
    feat_dim = models[0].feat_dim if len(models) > 0 else 96
    channels = list(models[0].channels) if len(models) > 0 else [20, 40, 80, 112]
    config = {
        "window_size": window_size,
        "ma_window": ma_window,
        "horizon": horizon,
        "channels": channels,
        "feat_dim": feat_dim,
    }
    if train_meta:
        config.update(train_meta)

    checkpoint = {
        "num_models": len(models),
        "config": config,
        "state_dicts": [m.state_dict() for m in models],
    }
    torch.save(checkpoint, save_path)
    print(f"模型权重已成功保存至硬盘: {save_path} | 配置: {config}", flush=True)


# ==============================================================================
# 7. 主程序入口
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

    # 1. 构建 3 通道亚像素图像张量 (3, 128, 216)，自动识别 USDJPY 点值乘数为 100.0
    X_imgs, y_labels, valid_times, exit_times, fwd_rets = build_hourly_dataset(
        df=raw_1h,
        window_size=72,
        horizon=8,
        ma_window=24,
        min_move_pips=10.0,        # 真实 10.0 pips（过滤底部 30% 无意义微幅盘整）
        img_height=128,
        pip_multiplier=pip_mult,
    )
    print(f"生成图像张量: X.shape = {X_imgs.shape} | 正样本占比 = {y_labels.mean():.2%}", flush=True)

    # 2. 训练至 8 月 31 日结束，回测自 9 月 1 日开始
    TRAIN_END_DATE = "2026-08-31 23:59:59"
    BACKTEST_START_DATE = "2026-09-01 00:00:00"

    bt_df, bt_vectors, models, train_meta = train_and_backtest_hourly_ensemble(
        X=X_imgs,
        y=y_labels,
        dates=valid_times,
        exit_dates=exit_times,
        fwd_rets=fwd_rets,
        backend_ctx=backend_ctx,
        train_end=TRAIN_END_DATE,
        backtest_start=BACKTEST_START_DATE,
        seeds=(101, 202, 303, 404, 505, 606, 707, 808),
        channels=(20, 40, 80, 112), # 单模型 57.7 万参数
        feat_dim=96,
        epochs=35,
        warmup_epochs=4,
        lr=5e-4,
        weight_decay=1e-2,
        dropout_p=0.40,
        label_smoothing=0.05,
        ema_decay=0.992,
    )

    # 3. 信号触发阈值
    USE_QUANTILE = False
    BULL_PROB_TH = 0.80
    BEAR_PROB_TH = 0.20
    NEUTRAL_LINE = 0.50

    bull_th, bear_th, bull_desc, bear_desc = resolve_signal_thresholds(
        bt_df["Pred_Prob_Up"],
        use_quantile=USE_QUANTILE,
        bull_param=BULL_PROB_TH,
        bear_param=BEAR_PROB_TH,
        neutral_line=NEUTRAL_LINE,
    )

    bull_sig = bt_df[(bt_df["Pred_Prob_Up"] >= bull_th) & (bt_df["Pred_Prob_Up"] > NEUTRAL_LINE)]
    bear_sig = bt_df[(bt_df["Pred_Prob_Up"] <= bear_th) & (bt_df["Pred_Prob_Up"] < NEUTRAL_LINE)]

    print(
        f"\n=== 回测信号诊断 (9/1起总样本: {len(bt_df)} | "
        f"最高预测做多概率: {bt_df['Pred_Prob_Up'].max():.4f} | "
        f"最低预测做多概率: {bt_df['Pred_Prob_Up'].min():.4f}) ==="
    )
    if len(bull_sig) > 0:
        avg_bull_pips = ((raw_1h.loc[bull_sig.index, "Close"].shift(-8) - raw_1h.loc[bull_sig.index, "Close"]) * pip_mult).mean()
        print(
            f"看多信号 ({bull_desc}): 触发 {len(bull_sig)} 次 | "
            f"实际胜率 = {bull_sig['Actual_Up'].mean():.2%} | "
            f"平均毛收益 = {avg_bull_pips:.2f} pips"
        )
    else:
        print(f"看多信号 ({bull_desc}): 触发 0 次（当前区间无 >= {bull_th:.2f} 的高胜率做多机会，保持空仓）")

    if len(bear_sig) > 0:
        avg_bear_pips = (-(raw_1h.loc[bear_sig.index, "Close"].shift(-8) - raw_1h.loc[bear_sig.index, "Close"]) * pip_mult).mean()
        print(
            f"看空信号 ({bear_desc}): 触发 {len(bear_sig)} 次 | "
            f"实际胜率 = {(1 - bear_sig['Actual_Up']).mean():.2%} | "
            f"平均毛收益 = {avg_bear_pips:.2f} pips"
        )
    else:
        print(f"看空信号 ({bear_desc}): 触发 0 次（当前区间无 <= {bear_th:.2f} 的高胜率做空机会，保持空仓）")

    # 4. 输出 9 月 1 日以来的看多与看空信号逐笔明细
    bull_details, bear_details = export_and_print_signal_details(
        raw_1h=raw_1h,
        bt_df=bt_df,
        horizon=8,
        use_quantile=USE_QUANTILE,
        bull_param=BULL_PROB_TH,
        bear_param=BEAR_PROB_TH,
        neutral_line=NEUTRAL_LINE,
        spread_pips=0.2,
        pip_multiplier=pip_mult,
    )

    # 5. 保存紧凑版高精度集成模型权重与配置
    train_meta.update({
        "pip_multiplier": pip_mult,
        "use_quantile": USE_QUANTILE,
        "bull_prob_th": BULL_PROB_TH,
        "bear_prob_th": BEAR_PROB_TH,
        "neutral_line": NEUTRAL_LINE,
    })
    save_jbx_ensemble(
        models=models,
        save_path=r"JBX_USDJPY_1h_20261204.pt",
        window_size=72,
        ma_window=24,
        horizon=8,
        train_meta=train_meta,
    )