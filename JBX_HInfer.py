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
# 1. 路径与推理参数配置（已对齐你本地的 USDJPY1H.csv 与权重路径）
# ==============================================================================
WEIGHT_PATH = Path(r"JBX_USDJPY_1h_20261203.pt")
MARKET_DATA_PATH = Path(r"USDJPY1H.20261201.csv")

# 导出文件路径
HIST_OUTPUT_CSV = Path(r"USDJPY1H_infer_20261201.csv")
BRANCH_OUTPUT_CSV = Path(r"USDJPY1H_next_hour_branches.csv")

# 历史区间推理设置
INFER_START = "2026-12-01 00:00:00"   # 历史纯样本外推理起始时间
WARMUP_BARS = 120                     # 预热保留的K线根数（满足 72窗口 + 48慢速均线）
BATCH_SIZE = 512                       # 适配10GB可用内存，峰值占用低于700MB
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
# 3. 高分辨率三通道亚像素渲染器（与训练代码像素级完全一致）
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
# 4A. 历史纯样本外推理特征构建器
# ==============================================================================
def build_inference_dataset(
    df: pd.DataFrame,
    infer_start: str,
    window_size: int = 72,
    ma_window: int = 24,
    horizon: int = 8,
    img_height: int = 128,
    warmup_bars: int = 120,
) -> tuple[np.ndarray, pd.DataFrame]:
    infer_ts = pd.Timestamp(infer_start)

    pos_after = int(df.index.searchsorted(infer_ts, side="left"))
    if pos_after >= len(df):
        raise ValueError(f"数据中不存在 {infer_ts} 及之后的K线，当前数据最晚时间为 {df.index.max()}")

    slice_start = max(0, pos_after - max(warmup_bars, window_size + ma_window * 2))
    data = df.iloc[slice_start:].copy()

    if len(data) < window_size:
        raise ValueError(
            f"包含预热期在内总K线仅 {len(data)} 根，不足以构建 window_size={window_size} 的图像窗口。"
        )

    data["MA_Fast"] = data["Close"].rolling(window=max(4, ma_window // 3), min_periods=1).mean()
    data["MA_Mid"] = data["Close"].rolling(window=ma_window, min_periods=1).mean()
    data["MA_Slow"] = data["Close"].rolling(window=ma_window * 2, min_periods=1).mean()

    if "Volume" in data.columns and data["Volume"].sum() > 0:
        data["Activity"] = data["Volume"].astype(float)
    else:
        data["Activity"] = (data["High"] - data["Low"]) * 10000.0

    data["Exit_Time"] = data.index.to_series().shift(-horizon)
    data["Exit_Price"] = data["Close"].shift(-horizon)
    data["Realized_Ret"] = data["Close"].shift(-horizon) / data["Close"] - 1.0

    ohlc_all = data[["Open", "High", "Low", "Close"]].values
    ma_fast_all = data["MA_Fast"].values
    ma_mid_all = data["MA_Mid"].values
    ma_slow_all = data["MA_Slow"].values
    act_all = data["Activity"].values
    hours_all = data.index.hour.values + data.index.minute.values / 60.0
    times_all = data.index

    X_list = []
    meta_rows = []

    for t in range(window_size - 1, len(data)):
        curr_dt = times_all[t]
        if curr_dt < infer_ts:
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
        meta_rows.append(
            {
                "Trigger_Time": curr_dt,
                "Entry_Price": float(data["Close"].iloc[t]),
                "Exit_Time": data["Exit_Time"].iloc[t],
                "Exit_Price": float(data["Exit_Price"].iloc[t]) if pd.notna(data["Exit_Price"].iloc[t]) else np.nan,
                "Realized_Ret": float(data["Realized_Ret"].iloc[t]) if pd.notna(data["Realized_Ret"].iloc[t]) else np.nan,
            }
        )

    if len(X_list) == 0:
        raise ValueError(
            f"在 {infer_ts} 之后没有足够的预热历史生成任何样本（当前有效预热K线仅 {pos_after} 根，需 >= {window_size} 根）。"
        )

    X_infer = np.asarray(X_list, dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)

    del data, X_list
    gc.collect()
    return X_infer, meta_df


# ==============================================================================
# 4B. 下一小时“价格分支预测”张量生成器（CPU Speculative Branching）
# ==============================================================================
def build_next_hour_branch_tensors(
    df: pd.DataFrame,
    window_size: int = 72,
    ma_window: int = 24,
    img_height: int = 128,
    pip_unit: float = 0.01,
    pip_min: int = -60,
    pip_max: int = 60,
    pip_step: int = 2,
    next_bar_time: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame, pd.Timestamp, float]:
    """
    基于最新已完成K线，构造未来1小时不同收盘价位（pip_min ~ pip_max）的假设K线，
    并拼接前 window_size-1 根真实历史K线生成分支预测图像张量。
    """
    fast_w = max(4, ma_window // 3)
    mid_w = ma_window
    slow_w = ma_window * 2

    need_hist = max(window_size + slow_w, 120)
    if len(df) < window_size - 1:
        raise ValueError(f"历史K线不足 {window_size - 1} 根，无法构建下一小时分支窗口。")

    data = df.iloc[-need_hist:].copy()
    data["MA_Fast"] = data["Close"].rolling(window=fast_w, min_periods=1).mean()
    data["MA_Mid"] = data["Close"].rolling(window=mid_w, min_periods=1).mean()
    data["MA_Slow"] = data["Close"].rolling(window=slow_w, min_periods=1).mean()

    has_real_vol = "Volume" in data.columns and data["Volume"].sum() > 0
    if has_real_vol:
        data["Activity"] = data["Volume"].astype(float)
    else:
        data["Activity"] = (data["High"] - data["Low"]) * 10000.0

    # 截取前 window_size - 1 (71) 根已确定历史窗口
    hist_len = window_size - 1
    ohlc_hist = data[["Open", "High", "Low", "Close"]].values[-hist_len:]
    ma_fast_hist = data["MA_Fast"].values[-hist_len:]
    ma_mid_hist = data["MA_Mid"].values[-hist_len:]
    ma_slow_hist = data["MA_Slow"].values[-hist_len:]
    act_hist = data["Activity"].values[-hist_len:]
    hours_hist = (data.index.hour.values + data.index.minute.values / 60.0)[-hist_len:]

    closes_recent = data["Close"].values
    last_dt = pd.Timestamp(data.index[-1])
    last_close = float(closes_recent[-1])
    next_dt = pd.Timestamp(next_bar_time) if next_bar_time else (last_dt + pd.Timedelta(hours=1))
    next_hour_val = float(next_dt.hour + next_dt.minute / 60.0)
    median_vol = float(np.median(act_hist[-24:])) if len(act_hist) > 0 else 1.0

    pip_offsets = np.arange(pip_min, pip_max + pip_step, pip_step, dtype=int)
    X_branches = []
    branch_rows = []

    for offset in pip_offsets:
        cand_close = round(last_close + float(offset) * pip_unit, 5)
        cand_open = last_close
        cand_high = max(cand_open, cand_close)
        cand_low = min(cand_open, cand_close)

        # 动态递推包含假定收盘价在内的三周期均线
        ma_fast_next = float(np.mean(np.append(closes_recent[-(fast_w - 1):], cand_close)))
        ma_mid_next = float(np.mean(np.append(closes_recent[-(mid_w - 1):], cand_close)))
        ma_slow_next = float(np.mean(np.append(closes_recent[-(slow_w - 1):], cand_close)))

        act_next = median_vol if has_real_vol else max(cand_high - cand_low, pip_unit) * 10000.0

        ohlc_72 = np.vstack([ohlc_hist, [[cand_open, cand_high, cand_low, cand_close]]])
        ma_fast_72 = np.append(ma_fast_hist, ma_fast_next)
        ma_mid_72 = np.append(ma_mid_hist, ma_mid_next)
        ma_slow_72 = np.append(ma_slow_hist, ma_slow_next)
        act_72 = np.append(act_hist, act_next)
        hours_72 = np.append(hours_hist, next_hour_val)

        img = render_precision_jbx_image(
            ohlc_window=ohlc_72,
            ma_fast=ma_fast_72,
            ma_mid=ma_mid_72,
            ma_slow=ma_slow_72,
            act_window=act_72,
            hours_window=hours_72,
            img_height=img_height,
        )
        X_branches.append(img)
        branch_rows.append(
            {
                "目标预测时间": next_dt,
                "基准现价": round(last_close, 5),
                "偏移(pips)": int(offset),
                "假定下小时收盘价": round(cand_close, 5),
                "涨跌幅(%)": round((cand_close / last_close - 1.0) * 100.0, 4),
            }
        )

    return np.asarray(X_branches, dtype=np.float32), pd.DataFrame(branch_rows), last_dt, last_close


# ==============================================================================
# 5. 网络结构定义（与训练代码完全一致）
# ==============================================================================
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.SiLU(inplace=True),
            nn.Linear(channels // reduction, channels),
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
    def __init__(self, in_channels: int = 3, feat_dim: int = 256, dropout_p: float = 0.25):
        super().__init__()
        self.stage1 = ResConvBlock(in_channels, 64, pool_size=(2, 1))
        self.stage2 = ResConvBlock(64, 128, pool_size=(2, 2))
        self.stage3 = ResConvBlock(128, 256, pool_size=(2, 2))
        self.stage4 = ResConvBlock(256, 384, pool_size=(2, 2))

        self.global_pool = nn.AdaptiveAvgPool2d((4, 12))
        self.recent_pool = nn.AdaptiveAvgPool2d((4, 3))

        in_linear = 384 * (4 * 12 + 4 * 3)
        self.feature_proj = nn.Sequential(
            nn.Linear(in_linear, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(inplace=True),
        )
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(feat_dim, 1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        g_feat = self.global_pool(f).flatten(1)
        recent_cols = min(3, f.shape[-1])
        r_feat = self.recent_pool(f[:, :, :, -recent_cols:]).flatten(1)
        return self.feature_proj(torch.cat([g_feat, r_feat], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_t = self.extract_features(x)
        return self.classifier(self.dropout(v_t)).squeeze(-1)


# ==============================================================================
# 6. 只读加载与纯 CPU 集成前向推理（不含任何训练或 .pt 写入操作）
# ==============================================================================
def calc_file_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_models_readonly(weight_path: Path) -> tuple[list[PrecisionJBXResNet], dict, str]:
    if not weight_path.exists():
        raise FileNotFoundError(f"找不到权重文件: {weight_path}")

    hash_before = calc_file_sha256(weight_path)
    print(f"[安全校验] 加载前权重 SHA-256: {hash_before}", flush=True)

    with open(weight_path, "rb") as f:
        ckpt = torch.load(f, map_location=DEVICE, weights_only=False)

    config = ckpt.get("config", {})
    state_dicts = ckpt["state_dicts"]
    in_channels = int(config.get("in_channels", 3))
    feat_dim = int(config.get("feat_dim", 256))

    models: list[PrecisionJBXResNet] = []
    for sd in state_dicts:
        model = PrecisionJBXResNet(in_channels=in_channels, feat_dim=feat_dim, dropout_p=0.25).to(DEVICE)
        model.load_state_dict(sd, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        models.append(model)

    print(f"[权重就绪] 成功只读加载 {len(models)} 个集成模型 | 训练截止日: {config.get('train_end', '未知')}", flush=True)
    return models, config, hash_before


@torch.inference_mode()
def predict_ensemble(
    models: list[PrecisionJBXResNet],
    X_infer: np.ndarray,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = TensorDataset(torch.from_numpy(X_infer))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    prob_batches = []
    for (x_batch,) in loader:
        x_batch = x_batch.to(DEVICE)
        batch_mat = np.column_stack(
            [torch.sigmoid(m(x_batch)).cpu().numpy().astype(np.float64) for m in models]
        )
        prob_batches.append(batch_mat)

    prob_matrix = np.concatenate(prob_batches, axis=0)
    mean_prob = prob_matrix.mean(axis=1)
    return mean_prob, prob_matrix


# ==============================================================================
# 7. 主执行流程（模块1: 历史样本外验证 + 模块2: 下一小时价格分支预测）
# ==============================================================================
def main() -> None:
    models, config, hash_before = load_models_readonly(WEIGHT_PATH)

    window_size = int(config.get("window_size", 72))
    ma_window = int(config.get("ma_window", 24))
    horizon = int(config.get("horizon", 8))
    img_height = int(config.get("img_height", 128))
    bull_th = float(config.get("bull_prob_th", 0.85))
    bear_th = float(config.get("bear_prob_th", 0.15))
    neutral_line = float(config.get("neutral_line", 0.50))

    raw_df = load_hourly_fx_data(MARKET_DATA_PATH)
    print(f"[数据加载] 原始行情范围: {raw_df.index.min()} 至 {raw_df.index.max()} | 共 {len(raw_df)} 根有效K线", flush=True)

    # --------------------------------------------------------------------------
    # 模块 1：2026-12-01 以来历史纯样本外逐小时推理
    # --------------------------------------------------------------------------
    X_infer, meta_df = build_inference_dataset(
        df=raw_df,
        infer_start=INFER_START,
        window_size=window_size,
        ma_window=ma_window,
        horizon=horizon,
        img_height=img_height,
        warmup_bars=WARMUP_BARS,
    )
    print(f"[张量就绪] 历史推理张量: {X_infer.shape} | 时段: {meta_df['Trigger_Time'].min()} 至 {meta_df['Trigger_Time'].max()}", flush=True)

    mean_prob, prob_matrix = predict_ensemble(models, X_infer, batch_size=BATCH_SIZE)

    meta_df["上涨概率"] = np.round(mean_prob, 4)
    meta_df["下跌概率"] = np.round(1.0 - mean_prob, 4)
    meta_df["模型最低概率"] = np.round(prob_matrix.min(axis=1), 4)
    meta_df["模型最高概率"] = np.round(prob_matrix.max(axis=1), 4)
    meta_df["模型极差"] = np.round(prob_matrix.max(axis=1) - prob_matrix.min(axis=1), 4)

    conditions = [
        (mean_prob >= bull_th) & (mean_prob > neutral_line),
        (mean_prob <= bear_th) & (mean_prob < neutral_line),
    ]
    meta_df["方向"] = np.select(conditions, ["看多(LONG)", "看空(SHORT)"], default="空仓观望")

    direction_sign = np.select(conditions, [1.0, -1.0], default=0.0)
    gross_pips = ((meta_df["Exit_Price"] - meta_df["Entry_Price"]) / PIP_UNIT) * direction_sign
    meta_df["事后净收益(pips)"] = np.where(
        (direction_sign != 0.0) & meta_df["Exit_Price"].notna(),
        np.round(gross_pips - SPREAD_PIPS, 2),
        np.nan,
    )

    print("\n" + "=" * 116)
    print(f"【一、{INFER_START} 起纯样本外逐小时推理结果】 做多门槛 >= {bull_th:.2f} | 做空门槛 <= {bear_th:.2f}")
    print("=" * 116)
    for _, row in meta_df.iterrows():
        t_str = str(row["Trigger_Time"])
        p_str = f"上涨概率={row['上涨概率']:.4f} ({row['模型最低概率']:.4f}~{row['模型最高概率']:.4f})"
        sig_str = row["方向"]
        if sig_str == "空仓观望":
            pnl_str = "-"
        elif pd.notna(row["事后净收益(pips)"]):
            pnl_str = f"已平仓净收益: {row['事后净收益(pips)']:+.2f} pips"
        else:
            pnl_str = "【最新未满8H，持仓观察】"
        print(f"{t_str:<20} | 现价={row['Entry_Price']:.5f} | {p_str} | {sig_str:<10} | {pnl_str}")

    triggered = meta_df[meta_df["方向"] != "空仓观望"]
    closed_trades = triggered.dropna(subset=["事后净收益(pips)"])
    print("\n" + "-" * 116)
    print(
        f"[历史推理汇总] 共评估 {len(meta_df)} 根小时K线 | 触发信号={len(triggered)} 笔 | "
        f"已满8H平仓={len(closed_trades)} 笔 | 胜率={(closed_trades['事后净收益(pips)'] > 0).mean():.2%} | "
        f"累计净收益={closed_trades['事后净收益(pips)'].sum():+.2f} pips"
    )
    saved_hist = safe_to_csv(meta_df, HIST_OUTPUT_CSV)

    # --------------------------------------------------------------------------
    # 模块 2：下一小时“价格分支预测”（CPU Speculative Branching）
    # --------------------------------------------------------------------------
    X_branches, branch_df, last_dt, last_close = build_next_hour_branch_tensors(
        df=raw_df,
        window_size=window_size,
        ma_window=ma_window,
        img_height=img_height,
        pip_unit=PIP_UNIT,
        pip_min=BRANCH_PIP_MIN,
        pip_max=BRANCH_PIP_MAX,
        pip_step=BRANCH_PIP_STEP,
        next_bar_time=NEXT_BAR_TIME,
    )
    b_mean_prob, b_prob_mat = predict_ensemble(models, X_branches, batch_size=BATCH_SIZE)

    branch_df["上涨概率(做多)"] = np.round(b_mean_prob, 4)
    branch_df["下跌概率(做空)"] = np.round(1.0 - b_mean_prob, 4)
    branch_df["8模型最低"] = np.round(b_prob_mat.min(axis=1), 4)
    branch_df["8模型最高"] = np.round(b_prob_mat.max(axis=1), 4)
    branch_df["模型极差"] = np.round(b_prob_mat.max(axis=1) - b_prob_mat.min(axis=1), 4)

    b_conds = [
        (b_mean_prob >= bull_th) & (b_mean_prob > neutral_line),
        (b_mean_prob <= bear_th) & (b_mean_prob < neutral_line),
    ]
    branch_df["分支触发指令"] = np.select(
        b_conds,
        ["【触发看多 LONG】", "【触发看空 SHORT】"],
        default="观望 (未达阈值)",
    )

    next_dt_str = str(branch_df["目标预测时间"].iloc[0])
    print("\n" + "=" * 116)
    print(
        f"【二、下一小时价格分支预测 (CPU Branch Speculation)】 "
        f"基准K线: {last_dt} (收盘={last_close:.5f}) -> 目标预测K线: {next_dt_str}"
    )
    print("=" * 116)
    for _, r in branch_df.iterrows():
        offset_str = f"{r['偏移(pips)']:+4d} pips" if r["偏移(pips)"] != 0 else "   0 pips(平盘)"
        consensus_tag = " [高共识]" if (r["分支触发指令"] != "观望 (未达阈值)" and r["模型极差"] <= 0.15) else ""
        print(
            f"假定收盘={r['假定下小时收盘价']:.5f} ({offset_str} | {r['涨跌幅(%)']:+6.3f}%) | "
            f"上涨概率={r['上涨概率(做多)']:.4f} | 下跌概率={r['下跌概率(做空)']:.4f} "
            f"(8模型:{r['8模型最低']:.4f}~{r['8模型最高']:.4f}) | {r['分支触发指令']}{consensus_tag}"
        )

    # 提取实盘触发临界点摘要
    bull_branches = branch_df[branch_df["分支触发指令"] == "【触发看多 LONG】"]
    bear_branches = branch_df[branch_df["分支触发指令"] == "【触发看空 SHORT】"]

    print("\n" + "-" * 116)
    print("【下一小时实盘触发临界点摘要】")
    if len(bull_branches) > 0:
        min_p, max_p = bull_branches["假定下小时收盘价"].min(), bull_branches["假定下小时收盘价"].max()
        min_pip, max_pip = bull_branches["偏移(pips)"].min(), bull_branches["偏移(pips)"].max()
        peak_row = bull_branches.loc[bull_branches["上涨概率(做多)"].idxmax()]
        print(
            f"  * 看多分支 (上涨概率 >= {bull_th:.2f}): 当下小时收盘位于 [{min_p:.5f} ~ {max_p:.5f}] "
            f"({min_pip:+d} ~ {max_pip:+d} pips) 时触发做多；峰值概率 {peak_row['上涨概率(做多)']:.4f} @ {peak_row['假定下小时收盘价']:.5f}"
        )
    else:
        peak_row = branch_df.loc[branch_df["上涨概率(做多)"].idxmax()]
        print(
            f"  * 看多分支 (上涨概率 >= {bull_th:.2f}): 当前 [{BRANCH_PIP_MIN:+d}, {BRANCH_PIP_MAX:+d}] pips 区间内无触发点"
            f"（最高上涨概率仅 {peak_row['上涨概率(做多)']:.4f} @ {peak_row['假定下小时收盘价']:.5f}）"
        )

    if len(bear_branches) > 0:
        min_p, max_p = bear_branches["假定下小时收盘价"].min(), bear_branches["假定下小时收盘价"].max()
        min_pip, max_pip = bear_branches["偏移(pips)"].min(), bear_branches["偏移(pips)"].max()
        peak_row = bear_branches.loc[bear_branches["下跌概率(做空)"].idxmax()]
        print(
            f"  * 看空分支 (下跌概率 >= {1.0 - bear_th:.2f}): 当下小时收盘位于 [{min_p:.5f} ~ {max_p:.5f}] "
            f"({min_pip:+d} ~ {max_pip:+d} pips) 时触发做空；峰值下跌概率 {peak_row['下跌概率(做空)']:.4f} @ {peak_row['假定下小时收盘价']:.5f}"
        )
    else:
        peak_row = branch_df.loc[branch_df["下跌概率(做空)"].idxmax()]
        print(
            f"  * 看空分支 (下跌概率 >= {1.0 - bear_th:.2f}): 当前 [{BRANCH_PIP_MIN:+d}, {BRANCH_PIP_MAX:+d}] pips 区间内无触发点"
            f"（最高下跌概率仅 {peak_row['下跌概率(做空)']:.4f} @ {peak_row['假定下小时收盘价']:.5f}）"
        )

    saved_branch = safe_to_csv(branch_df, BRANCH_OUTPUT_CSV)
    print(f"\n[文件导出] 历史推理表 -> {saved_hist}")
    print(f"[文件导出] 下一小时价格分支表 -> {saved_branch}")

    # 校验 .pt 权重哈希零变化
    hash_after = calc_file_sha256(WEIGHT_PATH)
    assert hash_before == hash_after, "警告：权重文件 SHA-256 发生变化！"
    print(f"[完整性确认] 推理结束，{WEIGHT_PATH.name} SHA-256 校验完全一致，零修改。", flush=True)


if __name__ == "__main__":
    main()