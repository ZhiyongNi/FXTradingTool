import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# 强制启用严格 FP32 矩阵运算精度（关闭 TF32 近似加速）
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("highest")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_signal_thresholds(
    probs: pd.Series,
    use_quantile: bool = False,
    bull_param: float = 0.85,
    bear_param: float = 0.15,
    neutral_line: float = 0.50,
) -> tuple[float, float, str, str]:
    """
    统一解析看多/看空触发门槛：
    - use_quantile=False（当前默认）：硬编码绝对概率阈值（>= 0.85 做多，<= 0.15 做空），达不到则空仓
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
        bull_desc = f"硬编码绝对概率门槛 -> >= {bull_th:.4f}"
        bear_desc = f"硬编码绝对概率门槛 -> <= {bear_th:.4f}"
    return bull_th, bear_th, bull_desc, bear_desc


# ==============================================================================
# 1. 小时级 CSV 专用加载器（兼容 YYYY-MM-DD HH:MM:SS 格式与中英文表头）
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

    # 剔除完全无波动的周末幽灵K线
    df = df.dropna(subset=req_cols)
    df = df[(df["High"] - df["Low"]) > 0]
    return df


# ==============================================================================
# 2. 高分辨率三通道亚像素渲染器：(3, 128, 3*L)
#    - Channel 0: 纯 OHLC K线形态（亚像素线性抗锯齿，无任何指标遮挡）
#    - Channel 1: 多周期均线 (MA_8 / MA_24 / MA_48)（亚像素抗锯齿）
#    - Channel 2: 活跃度柱 + 24小时交易时段周期编码 (sin/cos)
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

    price_h = int(round(img_height * 0.8125))  # 128 * 0.8125 = 104 行价格区
    act_h = img_height - price_h               # 下方 24 行活跃度区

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

        # Channel 0: 纯净 OHLC 亚像素绘制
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

        # Channel 1: 多周期均线独立通道（不与影线互相覆盖）
        if not np.isnan(ma_fast[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_fast[d]), col_o, 1.0)
        if not np.isnan(ma_mid[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_mid[d]), col_m, 1.0)
        if not np.isnan(ma_slow[d]):
            draw_subpixel_point(1, price_to_exact_row(ma_slow[d]), col_c, 1.0)

        # Channel 2: 活跃度柱 + 24小时交易时段周期编码
        r_a = act_to_row(act_window[d])
        img[2, r_a:img_height, col_m] = 1.0
        rad = 2.0 * np.pi * (hours_window[d] / 24.0)
        img[2, 0:4, col_o] = float(0.5 * (np.sin(rad) + 1.0))
        img[2, 0:4, col_c] = float(0.5 * (np.cos(rad) + 1.0))

    return img


# ==============================================================================
# 3. 构建小时级高精度数据集
# ==============================================================================
def build_hourly_dataset(
    df: pd.DataFrame,
    window_size: int = 48,
    horizon: int = 8,
    ma_window: int = 24,
    min_move_pips: float = 3.0,
    max_gap_hours: float = 12.0,
    img_height: int = 128,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex, np.ndarray]:
    data = df.sort_index().copy()
    data["MA_Fast"] = data["Close"].rolling(window=max(4, ma_window // 3), min_periods=1).mean()
    data["MA_Mid"] = data["Close"].rolling(window=ma_window, min_periods=1).mean()
    data["MA_Slow"] = data["Close"].rolling(window=ma_window * 2, min_periods=1).mean()

    if "Volume" in data.columns and data["Volume"].sum() > 0:
        data["Activity"] = data["Volume"].astype(float)
    else:
        data["Activity"] = (data["High"] - data["Low"]) * 10000.0

    data["Fwd_Pips"] = (data["Close"].shift(-horizon) - data["Close"]) * 10000.0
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

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        pd.DatetimeIndex(dt_list),
        pd.DatetimeIndex(exit_dt_list),
        np.asarray(ret_list, dtype=np.float32),
    )


# ==============================================================================
# 4. 高容量残差注意力网络（ResNet + SE Channel Attention + 右边缘决策区聚焦）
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

        # 全局多时段网格池化（保留 4 小时颗粒度，避免过度平均）
        self.global_pool = nn.AdaptiveAvgPool2d((4, 12))
        # 右边缘触发决策区独立池化（专门锁定最后 6 小时的精细 K 线结构）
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


class ModelEMA:
    """参数指数移动平均（EMA）：平滑末期梯度噪声，提升概率输出收敛精度"""
    def __init__(self, model: nn.Module, decay: float = 0.995):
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
# 5. 高精度深度集成训练与回测（8模型 + 60 Epoch + 预热余弦退火 + EMA）
# ==============================================================================
def train_and_backtest_hourly_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    exit_dates: pd.DatetimeIndex,
    fwd_rets: np.ndarray,
    train_end: str | pd.Timestamp = "2026-11-30 23:59:59",
    backtest_start: str | pd.Timestamp = "2026-09-01 00:00:00",
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808),
    epochs: int = 60,
    warmup_epochs: int = 5,
    batch_size: int = 64,
    lr: float = 8e-4,
    ema_decay: float = 0.995,
    infer_batch_size: int = 256,
) -> tuple[pd.DataFrame, np.ndarray, list[PrecisionJBXResNet], dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cutoff = pd.Timestamp(train_end)
    bt_start = pd.Timestamp(backtest_start)

    # 1. 训练集：学习至 11 月 30 日结束（平仓时间亦不越过 11 月 30 日）
    train_mask = (dates <= train_cutoff) & (exit_dates <= train_cutoff)
    if not np.any(train_mask):
        raise ValueError(f"在 train_end={train_cutoff} 之前没有可用的训练样本，请检查 CSV 时间范围。")

    # 2. 回测集：自 9 月 1 日开始至数据集末尾
    bt_mask = dates >= bt_start
    if not np.any(bt_mask):
        raise ValueError(f"在 backtest_start={bt_start} 之后没有可用的回测样本，请检查 CSV 时间范围。")

    X_train, y_train = X[train_mask], y[train_mask]
    dates_train = dates[train_mask]

    X_bt, y_bt = X[bt_mask], y[bt_mask]
    dates_bt = dates[bt_mask]
    rets_bt = fwd_rets[bt_mask]

    print(f"\n[计算设备] {device} | 集成规模: {len(seeds)} 个高精度 ResNet-SE 模型 | 每模型 {epochs} Epochs + EMA({ema_decay})")
    print(
        f"[训练集区间] {dates_train.min()} 至 {dates_train.max()} "
        f"(标签最晚平仓: {exit_dates[train_mask].max()}) | 共 {len(X_train)} 个有效训练样本"
    )
    print(
        f"[回测集区间] {dates_bt.min()} 至 {dates_bt.max()} "
        f"| 共 {len(X_bt)} 个回测样本（含 9/1~11/30 训练重叠期）"
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    bt_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_bt)),
        batch_size=infer_batch_size,
        shuffle=False,
    )

    probs_ensemble_64 = np.zeros(len(X_bt), dtype=np.float64)
    feats_ensemble_64 = np.zeros((len(X_bt), 256), dtype=np.float64)
    models: list[PrecisionJBXResNet] = []

    total_models = len(seeds)
    total_epochs_all = total_models * epochs
    total_batches_per_epoch = len(train_loader)
    t_global_start = time.perf_counter()

    def _fmt_duration(sec: float) -> str:
        sec = max(0, int(round(sec)))
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m:02d}m{s:02d}s"

    for idx, seed in enumerate(seeds, start=1):
        t_model_start = time.perf_counter()
        print(f"\n>>> 开始训练模型 [{idx}/{total_models}] (Seed={seed}) | 每轮 {total_batches_per_epoch} Batches", flush=True)
        set_seed(seed)
        model = PrecisionJBXResNet(in_channels=3, feat_dim=256, dropout_p=0.25).to(device)
        ema = ModelEMA(model, decay=ema_decay)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, eps=1e-8)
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
            model.train()
            running_loss = 0.0
            sample_count = 0
            for b_idx, (bx, by) in enumerate(train_loader, start=1):
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ema.update(model)

                running_loss += float(loss.item()) * len(by)
                sample_count += len(by)

                if epoch == 1 and (b_idx == 1 or b_idx % 10 == 0 or b_idx == total_batches_per_epoch):
                    ep_elapsed = time.perf_counter() - t_ep_start
                    print(
                        f"    [首轮测速] Model {idx}/{total_models} | Epoch 1/{epochs} | "
                        f"Batch {b_idx:2d}/{total_batches_per_epoch} | "
                        f"BatchLoss={loss.item():.4f} | 本轮已耗时={ep_elapsed:.1f}s",
                        flush=True,
                    )

            scheduler.step()
            final_loss = running_loss / max(1, sample_count)

            ep_sec = time.perf_counter() - t_ep_start
            total_elapsed = time.perf_counter() - t_global_start
            done_epochs = (idx - 1) * epochs + epoch
            eta_sec = (total_elapsed / done_epochs) * (total_epochs_all - done_epochs)
            cur_lr = optimizer.param_groups[0]["lr"]

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(
                    f"  [Model {idx}/{total_models} | Epoch {epoch:2d}/{epochs}] "
                    f"全局进度: {done_epochs:3d}/{total_epochs_all} ({done_epochs/total_epochs_all:5.1%}) | "
                    f"TrainLoss={final_loss:.5f} | LR={cur_lr:.2e} | "
                    f"单轮={ep_sec:.1f}s | 已耗时={_fmt_duration(total_elapsed)} | 预计剩余={_fmt_duration(eta_sec)}",
                    flush=True,
                )

        # 使用平滑收敛后的 EMA 权重进行高精度推理
        eval_model = ema.ema_model.to(device).eval()
        model_probs = []
        model_feats = []
        with torch.no_grad():
            for (bx,) in bt_loader:
                bx = bx.to(device)
                p = torch.sigmoid(eval_model(bx)).cpu().numpy().astype(np.float64)
                f = eval_model.extract_features(bx).cpu().numpy().astype(np.float64)
                model_probs.append(p)
                model_feats.append(f)

        probs_np = np.concatenate(model_probs, axis=0)
        feats_np = np.concatenate(model_feats, axis=0)

        probs_ensemble_64 += probs_np / len(seeds)
        feats_ensemble_64 += feats_np / len(seeds)
        models.append(eval_model.cpu())

        model_elapsed = time.perf_counter() - t_model_start
        print(
            f"  -> 模型 [{idx}/{total_models}] (Seed={seed}) 训练与回测完成 | "
            f"末轮 Loss={final_loss:.5f} | 本模型耗时={_fmt_duration(model_elapsed)}",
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
        "model_type": "PrecisionJBXResNet",
        "in_channels": 3,
        "img_height": int(X.shape[2]),
        "train_start": str(dates_train.min()),
        "train_end": str(dates_train.max()),
        "train_samples": int(len(X_train)),
        "backtest_start": str(dates_bt.min()),
        "backtest_end": str(dates_bt.max()),
        "backtest_samples": int(len(X_bt)),
        "epochs": epochs,
        "ema_decay": ema_decay,
    }
    return bt_df, feats_ensemble_64.astype(np.float32), models, train_meta


def export_and_print_signal_details(
    raw_1h: pd.DataFrame,
    bt_df: pd.DataFrame,
    horizon: int = 8,
    use_quantile: bool = False,
    bull_param: float = 0.85,
    bear_param: float = 0.15,
    neutral_line: float = 0.50,
    spread_pips: float = 0.4,
    csv_path: str = "jbx_1h_signal_details.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(bt_df) == 0:
        print("\n回测集为空，跳过信号明细导出。")
        return pd.DataFrame(), pd.DataFrame()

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
        out["毛收益(pips)"] = (sub_df["Fwd_Ret"] * 10000.0 * direction).round(2)
        out["净收益(pips)"] = (out["毛收益(pips)"] - spread_pips).round(2)
        out["结果"] = np.where(out["净收益(pips)"] > 0, "盈利", "亏损")
        out["同向累计净点"] = out["净收益(pips)"].cumsum().round(2)
        return out

    bull_df = _build_side_ledger(df[bull_mask], direction=1, label="看多(LONG)")
    bear_df = _build_side_ledger(df[bear_mask], direction=-1, label="看空(SHORT)")

    print("\n" + "=" * 100)
    print(f"【看多信号逐笔明细】 {bull_desc} | 共 {len(bull_df)} 笔 | 点差扣除: {spread_pips} pips")
    print("=" * 100)
    print(bull_df.to_string() if len(bull_df) > 0 else "无满足硬编码概率阈值的看多记录（空仓观望）。")

    print("\n" + "=" * 100)
    print(f"【看空信号逐笔明细】 {bear_desc} | 共 {len(bear_df)} 笔 | 点差扣除: {spread_pips} pips")
    print("=" * 100)
    print(bear_df.to_string() if len(bear_df) > 0 else "无满足硬编码概率阈值的看空记录（空仓观望）。")

    all_signals = pd.concat([bull_df, bear_df]).sort_index()
    if len(all_signals) > 0:
        all_signals["双边累计净点"] = all_signals["净收益(pips)"].cumsum().round(2)
        all_signals.to_csv(csv_path, encoding="utf-8-sig")
        print(f"\n>>> 硬门槛信号逐笔明细表已导出至: {csv_path} (共 {len(all_signals)} 笔，可直接用 Excel 打开)")
    else:
        print("\n>>> 当前回测区间无任何触发硬编码概率阈值的多空信号，未生成交易明细文件。")

    return bull_df, bear_df


def save_jbx_ensemble(
    models: list[PrecisionJBXResNet],
    save_path: str = "jbx_1h_ensemble.pt",
    window_size: int = 48,
    ma_window: int = 24,
    horizon: int = 8,
    train_meta: dict | None = None,
) -> None:
    """将高精度集成模型的全部 EMA 权重参数与配置保存到硬盘"""
    config = {
        "window_size": window_size,
        "ma_window": ma_window,
        "horizon": horizon,
        "feat_dim": 256,
    }
    if train_meta:
        config.update(train_meta)

    checkpoint = {
        "num_models": len(models),
        "config": config,
        "state_dicts": [m.state_dict() for m in models],
    }
    torch.save(checkpoint, save_path)
    print(f"高精度模型权重已成功保存至硬盘: {save_path} | 配置元信息: {config}")


# ==============================================================================
# 6. 主程序入口
# ==============================================================================
if __name__ == "__main__":
    raw_1h = load_hourly_fx_csv(r"USDJPY1H.csv")
    print(f"加载小时级数据: {raw_1h.index.min()} 至 {raw_1h.index.max()} | 共 {len(raw_1h)} 根K线", flush=True)

    # 1. 构建高分辨率 3 通道亚像素图像张量 (3, 128, 144)
    X_imgs, y_labels, valid_times, exit_times, fwd_rets = build_hourly_dataset(
        df=raw_1h,
        window_size=72,
        horizon=8,
        ma_window=24,
        min_move_pips=3.0,
        img_height=128,
    )
    print(f"生成高精度三通道图像张量: X.shape = {X_imgs.shape} | 正样本占比 = {y_labels.mean():.2%}", flush=True)

    # 2. 训练至 11 月 30 日结束，回测自 9 月 1 日开始
    TRAIN_END_DATE = "2026-08-31 23:59:59"
    BACKTEST_START_DATE = "2026-09-01 00:00:00"

    bt_df, bt_vectors, models, train_meta = train_and_backtest_hourly_ensemble(
        X=X_imgs,
        y=y_labels,
        dates=valid_times,
        exit_dates=exit_times,
        fwd_rets=fwd_rets,
        train_end=TRAIN_END_DATE,
        backtest_start=BACKTEST_START_DATE,
        seeds=(101, 202, 303, 404, 505, 606, 707, 808),
        epochs=60,
        warmup_epochs=5,
        batch_size=64,
        lr=8e-4,
        ema_decay=0.995,
    )

    # 3. 硬编码绝对概率阈值设置（达不到 0.85 则完全空仓不执行）
    USE_QUANTILE = False
    BULL_PROB_TH = 0.85   # 做多硬门槛：Pred_Prob_Up >= 0.85
    BEAR_PROB_TH = 0.15   # 做空硬门槛：Pred_Prob_Up <= 0.15（做空胜率 >= 0.85）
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
        f"\n=== 回测硬阈值信号诊断 (9/1起总样本: {len(bt_df)} | "
        f"最高预测做多概率: {bt_df['Pred_Prob_Up'].max():.4f} | "
        f"最低预测做多概率: {bt_df['Pred_Prob_Up'].min():.4f}) ==="
    )
    if len(bull_sig) > 0:
        print(
            f"看多信号 ({bull_desc}): 触发 {len(bull_sig)} 次 | "
            f"实际胜率 = {bull_sig['Actual_Up'].mean():.2%} | "
            f"平均收益 = {bull_sig['Fwd_Ret'].mean()*10000:.2f} pips"
        )
    else:
        print(f"看多信号 ({bull_desc}): 触发 0 次（当前区间无 >= {bull_th:.2f} 的高胜率做多机会，保持空仓）")

    if len(bear_sig) > 0:
        print(
            f"看空信号 ({bear_desc}): 触发 {len(bear_sig)} 次 | "
            f"实际胜率 = {(1 - bear_sig['Actual_Up']).mean():.2%} | "
            f"平均收益 = {-bear_sig['Fwd_Ret'].mean()*10000:.2f} pips"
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
    )

    # 5. 保存高精度集成模型权重与配置
    train_meta.update({
        "use_quantile": USE_QUANTILE,
        "bull_prob_th": BULL_PROB_TH,
        "bear_prob_th": BEAR_PROB_TH,
        "neutral_line": NEUTRAL_LINE,
    })
    save_jbx_ensemble(
        models=models,
        save_path=r"JBX_USDJPY_1h_20261202.pt",
        window_size=72,
        ma_window=24,
        horizon=8,
        train_meta=train_meta,
    )