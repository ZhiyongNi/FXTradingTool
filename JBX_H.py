import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    # 剔除完全无波动的周末幽灵K线（High == Low == Open == Close）
    df = df.dropna(subset=req_cols)
    df = df[(df["High"] - df["Low"]) > 0]
    return df


# ==============================================================================
# 2. 图像渲染器：将 L 小时窗口渲染为二值像素矩阵 (1, 64, 3*L)
# ==============================================================================
def render_hourly_jbx_image(
    ohlc_window: np.ndarray,
    ma_window: np.ndarray,
    act_window: np.ndarray,
    img_height: int = 64,
) -> np.ndarray:
    L = ohlc_window.shape[0]
    img_width = L * 3
    img = np.zeros((img_height, img_width), dtype=np.float32)

    price_h = int(round(img_height * 0.8))  # 上方 51 行：价格与均线
    act_h = img_height - price_h            # 下方 13 行：小时波幅/Tick活跃度

    valid_ma = ma_window[~np.isnan(ma_window)]
    valid_prices = np.concatenate([ohlc_window[:, 1], ohlc_window[:, 2], valid_ma])
    p_max = float(np.max(valid_prices))
    p_min = float(np.min(valid_prices))
    p_span = max(p_max - p_min, 1e-8)

    # 小时线偶发数据尖峰防护：用 95% 分位数做活跃度上限，避免一根极端针把其余47小时压平
    act_cap = max(float(np.percentile(act_window, 95)), 1e-8)

    def price_to_row(p: float) -> int:
        r = int(np.round((p_max - p) / p_span * (price_h - 1)))
        return int(np.clip(r, 0, price_h - 1))

    def act_to_row(a: float) -> int:
        ratio = min(max(a, 0.0) / act_cap, 1.0)
        r = int(np.round((img_height - 1) - ratio * (act_h - 1)))
        return int(np.clip(r, price_h, img_height - 1))

    for d in range(L):
        o, h, l, c = ohlc_window[d]
        ma_val = ma_window[d]
        act_val = act_window[d]

        col_o, col_m, col_c = 3 * d, 3 * d + 1, 3 * d + 2
        r_o, r_h, r_l, r_c = price_to_row(o), price_to_row(h), price_to_row(l), price_to_row(c)

        img[r_o, col_o] = 1.0
        img[min(r_h, r_l) : max(r_h, r_l) + 1, col_m] = 1.0
        if not np.isnan(ma_val):
            img[price_to_row(ma_val), col_m] = 1.0
        img[r_c, col_c] = 1.0

        r_a = act_to_row(act_val)
        img[r_a:img_height, col_m] = 1.0

    return img[None, :, :]


# ==============================================================================
# 3. 构建小时级无泄露数据集（含成本阈值过滤与休市断层检查）
# ==============================================================================
def build_hourly_dataset(
    df: pd.DataFrame,
    window_size: int = 48,        # 48小时（2个完整交易日循环）
    horizon: int = 8,             # 预测未来 8 小时方向（约1个完整交易时段）
    ma_window: int = 24,          # 24小时均线（1日均线）
    min_move_pips: float = 3.0,   # 训练时过滤掉波动小于 3 pips 的微幅噪音样本
    max_gap_hours: float = 12.0,  # 若预测跨度内包含周末长时间休市（>12小时），剔除该标签
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    data = df.sort_index().copy()
    data["MA"] = data["Close"].rolling(window=ma_window, min_periods=1).mean()

    # 若有 TickVolume / Volume 则使用，否则用小时波幅 (High - Low) pips 刻画亚欧美盘活跃度切换
    if "Volume" in data.columns and data["Volume"].sum() > 0:
        data["Activity"] = data["Volume"].astype(float)
    else:
        data["Activity"] = (data["High"] - data["Low"]) * 10000.0

    data["Fwd_Pips"] = (data["Close"].shift(-horizon) - data["Close"]) * 10000.0
    data["Fwd_Ret"] = data["Close"].shift(-horizon) / data["Close"] - 1.0
    # 计算预测起点到终点的实际物理小时跨度，用于过滤跨周末标签
    data["Horizon_Hours"] = (
        (data.index.to_series().shift(-horizon) - data.index.to_series()).dt.total_seconds() / 3600.0
    )

    ohlc_all = data[["Open", "High", "Low", "Close"]].values
    ma_all = data["MA"].values
    act_all = data["Activity"].values
    fwd_pips_all = data["Fwd_Pips"].values
    fwd_ret_all = data["Fwd_Ret"].values
    span_hours_all = data["Horizon_Hours"].values
    times_all = data.index

    X_list, y_list, dt_list, ret_list = [], [], [], []
    for t in range(window_size - 1, len(data) - horizon):
        pips = fwd_pips_all[t]
        span_h = span_hours_all[t]
        if np.isnan(pips) or np.isnan(span_h):
            continue
        # 剔除跨周末的标签（例如周五晚预测到周一早，中间隔了48小时周末休市风险）
        if span_h > horizon + max_gap_hours:
            continue
        # 剔除幅度小于 min_move_pips 的无效噪音样本，让 CNN 专注学习有效突破
        if abs(pips) < min_move_pips:
            continue

        start_idx = t - window_size + 1
        end_idx = t + 1
        img = render_hourly_jbx_image(
            ohlc_window=ohlc_all[start_idx:end_idx],
            ma_window=ma_all[start_idx:end_idx],
            act_window=act_all[start_idx:end_idx],
        )
        X_list.append(img)
        y_list.append(1.0 if pips > 0.0 else 0.0)
        dt_list.append(times_all[t])
        ret_list.append(fwd_ret_all[t])

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        pd.DatetimeIndex(dt_list),
        np.asarray(ret_list, dtype=np.float32),
    )


# ==============================================================================
# 4. 轻量级矩形核 CNN（自适应任意窗口宽度 L）
# ==============================================================================
class HourlyJBXCNN(nn.Module):
    def __init__(self, in_channels: int = 1, feat_dim: int = 128, dropout_p: float = 0.5):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(64, 128, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),  # 第2层起适度压缩时间宽度，扩大跨时段视野

            nn.Conv2d(128, 256, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )
        self.feature_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(256 * 2 * 4, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(feat_dim, 1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_proj(self.conv_blocks(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_t = self.extract_features(x)
        return self.classifier(self.dropout(v_t)).squeeze(-1)


# ==============================================================================
# 5. 集成训练与样本外预测（严格按小时根数设置隔离带）
# ==============================================================================
def train_hourly_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    fwd_rets: np.ndarray,
    train_ratio: float = 0.70,
    embargo_bars: int = 72,       # 必须 >= window_size + horizon
    seeds: tuple[int, ...] = (101, 202, 303),
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 8e-4,
) -> tuple[pd.DataFrame, np.ndarray, list[HourlyJBXCNN]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_idx = int(len(X) * train_ratio)
    test_start = split_idx + embargo_bars
    if test_start >= len(X):
        raise ValueError("小时样本量不足，请检查 CSV 行数或调小 window_size / embargo_bars。")

    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[test_start:], y[test_start:]
    dates_test = dates[test_start:]
    rets_test = fwd_rets[test_start:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_test_tensor = torch.from_numpy(X_test).to(device)

    models: list[HourlyJBXCNN] = []
    probs_ensemble = np.zeros(len(X_test), dtype=np.float32)
    feats_ensemble = np.zeros((len(X_test), 128), dtype=np.float32)

    for seed in seeds:
        set_seed(seed)
        model = HourlyJBXCNN(in_channels=1, feat_dim=128, dropout_p=0.5).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        for _ in range(epochs):
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(X_test_tensor)).cpu().numpy()
            feats = model.extract_features(X_test_tensor).cpu().numpy()

        probs_ensemble += probs / len(seeds)
        feats_ensemble += feats / len(seeds)
        models.append(model)

    oos_df = pd.DataFrame(
        {
            "Actual_Up": y_test,
            "Fwd_Ret": rets_test,
            "Pred_Prob_Up": probs_ensemble,
        },
        index=dates_test,
    )
    return oos_df, feats_ensemble, models


# ==============================================================================
# 6. 主程序入口
# ==============================================================================
if __name__ == "__main__":
    # 替换为你的小时级 CSV 文件路径（包含 Datetime, Open, High, Low, Close）
    raw_1h = load_hourly_fx_csv(r"USDJPY1H.csv")
    print(f"加载小时级数据: {raw_1h.index.min()} 至 {raw_1h.index.max()} | 共 {len(raw_1h)} 根K线")

    # 1. 构建 48小时窗口 -> 预测未来 8小时有效波动方向 (过滤 <3 pips 噪音)
    X_imgs, y_labels, valid_times, fwd_rets = build_hourly_dataset(
        df=raw_1h,
        window_size=48,
        horizon=8,
        ma_window=24,
        min_move_pips=3.0,
    )
    print(f"生成有效图像张量: X.shape = {X_imgs.shape} | 正样本占比 = {y_labels.mean():.2%}")

    # 2. 集成训练与样本外预测
    oos_df, oos_vectors, models = train_hourly_ensemble(
        X=X_imgs,
        y=y_labels,
        dates=valid_times,
        fwd_rets=fwd_rets,
        train_ratio=0.70,
        embargo_bars=72,
    )

    # 3. 评估高置信度区间（p > 0.55 做多 / p < 0.45 做空）的样本外胜率
    bull_sig = oos_df[oos_df["Pred_Prob_Up"] > 0.55]
    bear_sig = oos_df[oos_df["Pred_Prob_Up"] < 0.45]
    print(f"\n=== 样本外信号诊断 (总测试样本: {len(oos_df)}) ===")
    if len(bull_sig) > 0:
        print(f"看多信号 (>0.55): 触发 {len(bull_sig)} 次 | 实际胜率 = {bull_sig['Actual_Up'].mean():.2%} | 平均收益 = {bull_sig['Fwd_Ret'].mean()*10000:.2f} pips")
    if len(bear_sig) > 0:
        print(f"看空信号 (<0.45): 触发 {len(bear_sig)} 次 | 实际胜率 = {(1 - bear_sig['Actual_Up']).mean():.2%} | 平均收益 = {-bear_sig['Fwd_Ret'].mean()*10000:.2f} pips")