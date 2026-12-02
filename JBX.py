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
# 1. 图像渲染器：将一维 OHLC 序列转化为 JBX (2023) 标准二值像素矩阵 (1, 64, 60)
# ==============================================================================
def render_jbx_ohlc_image(
    ohlc_window: np.ndarray,
    ma_window: np.ndarray,
    act_window: np.ndarray,
    img_height: int = 64,
) -> np.ndarray:
    """
    参数说明:
      ohlc_window : shape (L, 4) -> 按列依次为 [Open, High, Low, Close]
      ma_window   : shape (L,)   -> 滚动均线序列
      act_window  : shape (L,)   -> 底部活跃度柱状图指标（成交量、日内波幅ATR或中间价偏离点数）
      img_height  : 画布高度（默认 64 像素：上方 51 像素绘价格，下方 13 像素绘活跃度）
    返回:
      img         : shape (1, 64, 3*L)，仅含 0.0 与 1.0 的二值像素矩阵
    """
    L = ohlc_window.shape[0]
    img_width = L * 3
    img = np.zeros((img_height, img_width), dtype=np.float32)

    price_h = int(round(img_height * 0.8))  # 上方 4/5 区域 (行 0 .. 50)
    act_h = img_height - price_h            # 下方 1/5 区域 (行 51 .. 63)

    # 严格仅使用当前窗口内的局部极值进行归一化（杜绝任何未来信息泄露）
    valid_ma = ma_window[~np.isnan(ma_window)]
    valid_prices = np.concatenate([ohlc_window[:, 1], ohlc_window[:, 2], valid_ma])
    p_max = float(np.max(valid_prices))
    p_min = float(np.min(valid_prices))
    p_span = max(p_max - p_min, 1e-8)

    act_max = max(float(np.max(act_window)), 1e-8)

    def price_to_row(p: float) -> int:
        r = int(np.round((p_max - p) / p_span * (price_h - 1)))
        return int(np.clip(r, 0, price_h - 1))

    def act_to_row(a: float) -> int:
        r = int(np.round((img_height - 1) - (max(a, 0.0) / act_max) * (act_h - 1)))
        return int(np.clip(r, price_h, img_height - 1))

    for d in range(L):
        o, h, l, c = ohlc_window[d]
        ma_val = ma_window[d]
        act_val = act_window[d]

        col_o = 3 * d       # 左列：开盘价刻度
        col_m = 3 * d + 1   # 中列：最高-最低垂直实体 + 均线点 + 底部活跃度柱
        col_c = 3 * d + 2   # 右列：收盘价刻度

        r_o = price_to_row(o)
        r_h = price_to_row(h)
        r_l = price_to_row(l)
        r_c = price_to_row(c)

        img[r_o, col_o] = 1.0
        img[min(r_h, r_l) : max(r_h, r_l) + 1, col_m] = 1.0
        if not np.isnan(ma_val):
            img[price_to_row(ma_val), col_m] = 1.0
        img[r_c, col_c] = 1.0

        r_a = act_to_row(act_val)
        img[r_a:img_height, col_m] = 1.0

    return img[None, :, :]


# ==============================================================================
# 2. 构建无泄露滚动图像数据集（支持股票成交量或外汇 ATR / 中间价偏离度）
# ==============================================================================
def build_image_dataset(
    df: pd.DataFrame,
    window_size: int = 20,
    horizon: int = 5,
    ma_window: int = 20,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """
    为每个交易日 t 生成一张历史窗口图像 I_t，以及未来 horizon 日的二元收益标签 y_t ∈ {0, 1}
    """
    data = df.sort_index().copy()
    data["MA"] = data["Close"].rolling(window=ma_window, min_periods=1).mean()

    # 外汇场外市场无统一成交量时，自动优先使用中间价偏离度或日内波幅(High-Low)作为活跃度柱
    if "Volume" in data.columns and data["Volume"].notna().all():
        data["Activity"] = data["Volume"].astype(float)
    elif "Fixing" in data.columns and data["Fixing"].notna().all():
        data["Activity"] = (data["Close"] - data["Fixing"]).abs() * 10000.0
    else:
        data["Activity"] = (data["High"] - data["Low"]).clip(lower=1e-6) * 10000.0

    # 预测目标：未来 horizon 个交易日的累计收益符号
    data["Fwd_Ret"] = data["Close"].shift(-horizon) / data["Close"] - 1.0

    ohlc_all = data[["Open", "High", "Low", "Close"]].values
    ma_all = data["MA"].values
    act_all = data["Activity"].values
    fwd_ret_all = data["Fwd_Ret"].values
    dates_all = data.index

    X_list, y_list, dt_list, ret_list = [], [], [], []
    for t in range(window_size - 1, len(data) - horizon):
        if np.isnan(fwd_ret_all[t]):
            continue
        start_idx = t - window_size + 1
        end_idx = t + 1

        img = render_jbx_ohlc_image(
            ohlc_window=ohlc_all[start_idx:end_idx],
            ma_window=ma_all[start_idx:end_idx],
            act_window=act_all[start_idx:end_idx],
        )
        X_list.append(img)
        y_list.append(1.0 if fwd_ret_all[t] > 0.0 else 0.0)
        dt_list.append(dates_all[t])
        ret_list.append(fwd_ret_all[t])

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        pd.DatetimeIndex(dt_list),
        np.asarray(ret_list, dtype=np.float32),
    )


# ==============================================================================
# 3. 轻量级矩形核 CNN（贴合 K 线非对称纵横比 + 重度 Dropout 正则化）
# ==============================================================================
class JBXPriceCNN(nn.Module):
    def __init__(self, in_channels: int = 1, feat_dim: int = 128, dropout_p: float = 0.5):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            # 第1层：5x3 矩形卷积核捕捉单日/双日影线与均线穿越原语
            nn.Conv2d(in_channels, 64, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # 仅压缩纵向分辨率，保留完整时间列

            # 第2层：组合多日局部形态
            nn.Conv2d(64, 128, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),

            # 第3层：提取全局图表拓扑结构
            nn.Conv2d(128, 256, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )

        # 将空间特征图压缩为 128 维几何特征向量 v_t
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
        """抽取 128 维价格走势几何特征向量 v_t（可用于下游多因子拼接）"""
        return self.feature_proj(self.conv_blocks(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_t = self.extract_features(x)
        logits = self.classifier(self.dropout(v_t))
        return logits.squeeze(-1)


# ==============================================================================
# 4. 多随机种子集成训练与样本外预测（含 Embargo 隔离带防止滚动窗口泄露）
# ==============================================================================
def train_ensemble_and_predict(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    fwd_rets: np.ndarray,
    train_ratio: float = 0.70,
    embargo_days: int = 25,
    seeds: tuple[int, ...] = (101, 202, 303),
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[pd.DataFrame, np.ndarray, list[JBXPriceCNN]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_idx = int(len(X) * train_ratio)
    test_start = split_idx + embargo_days  # 隔离带：避免训练集末尾标签偷看测试集窗口
    if test_start >= len(X):
        raise ValueError("样本总数不足以支撑指定的 train_ratio 与 embargo_days，请增大样本量。")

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

    models: list[JBXPriceCNN] = []
    probs_ensemble = np.zeros(len(X_test), dtype=np.float32)
    feats_ensemble = np.zeros((len(X_test), 128), dtype=np.float32)

    for seed in seeds:
        set_seed(seed)
        model = JBXPriceCNN(in_channels=1, feat_dim=128, dropout_p=0.5).to(device)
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
            logits = model(X_test_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()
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
# 5. 可视化检查：渲染出的 64x60 K线像素矩阵 & 样本外概率信号
# ==============================================================================
def visualize_sample_and_predictions(sample_img: np.ndarray, oos_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 1.8]})

    # 左图：CNN 实际接收到的 64x60 黑白像素图像
    ax0 = axes[0]
    ax0.imshow(sample_img[0], cmap="gray", aspect="auto", interpolation="nearest")
    ax0.axhline(50.5, color="#EF4444", linestyle="--", linewidth=1.0, label="Price / Activity Split")
    ax0.set_title("CNN Input Tensor (64x60 Binary Pixels)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Time Axis (20 Days x 3 Pixels)")
    ax0.set_ylabel("Normalized Price & Activity")
    ax0.legend(loc="lower right", fontsize=8)

    # 右图：样本外预测上涨概率分布与多空阈值
    ax1 = axes[1]
    ax1.plot(oos_df.index, oos_df["Pred_Prob_Up"], color="#2563EB", linewidth=1.2, label="OOS Predicted P(R > 0)")
    ax1.axhline(0.50, color="#6B7280", linestyle="-", linewidth=0.8)
    ax1.axhline(0.55, color="#10B981", linestyle="--", linewidth=0.9, label="Bullish Filter (>0.55)")
    ax1.axhline(0.45, color="#EF4444", linestyle="--", linewidth=0.9, label="Bearish Filter (<0.45)")
    ax1.set_title("Out-of-Sample Predicted Upward Probability", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Probability p_t")
    ax1.set_ylim(0.25, 0.75)
    ax1.legend(loc="upper left", fontsize=8, ncol=3)
    ax1.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# 6. 主运行入口（接入真实 USD/CNY CSV 或运行内置仿真测试）
# ==============================================================================
if __name__ == "__main__":
    # --- 方式 A：接入真实日线 OHLC 数据（取消注释即可使用） ---
    # CSV 需包含列: Date, Open, High, Low, Close（若有 Fixing 或 Volume 列会自动识别利用）
    raw_df = pd.read_csv("usdcny_ohlc.csv", parse_dates=["Date"], index_col="Date")

    # --- 方式 B：生成带制度切换特征的仿真 OHLC 数据验证流程 ---
    np.random.seed(2026)
    n_days = 1200
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    close = np.zeros(n_days)
    open_p = np.zeros(n_days)
    high = np.zeros(n_days)
    low = np.zeros(n_days)
    close[0] = 6.5000

    for i in range(1, n_days):
        # 模拟交替出现的趋势段与震荡段
        drift = 0.0006 * np.sin(i / 60.0)
        shock = np.random.normal(drift, 0.0022)
        open_p[i] = close[i - 1] + np.random.normal(0, 0.0005)
        close[i] = open_p[i] + shock
        spread = abs(np.random.normal(0.0018, 0.0008))
        high[i] = max(open_p[i], close[i]) + spread * np.random.uniform(0.2, 0.8)
        low[i] = min(open_p[i], close[i]) - spread * np.random.uniform(0.2, 0.8)
    open_p[0], high[0], low[0] = close[0], close[0] + 0.001, close[0] - 0.001

    raw_df = pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close}, index=dates)

    # 1. 渲染全部滚动窗口图像 (20日窗口，预测未来 5 个交易日方向)
    X_imgs, y_labels, valid_dates, fwd_rets = build_image_dataset(
        df=raw_df, window_size=20, horizon=5, ma_window=20
    )
    print(f"已生成图像张量集合: X.shape = {X_imgs.shape}, 正样本占比 = {y_labels.mean():.2%}")

    # 2. 训练 3 种子集成 CNN 并进行样本外预测
    oos_results, oos_feature_vectors, trained_models = train_ensemble_and_predict(
        X=X_imgs,
        y=y_labels,
        dates=valid_dates,
        fwd_rets=fwd_rets,
        train_ratio=0.70,
        embargo_days=25,
        seeds=(101, 202, 303),
        epochs=18,
    )

    print(f"样本外抽取的几何特征向量矩阵维度: {oos_feature_vectors.shape} (样本数 x 128维)")
    print("\n=== 最新 5 个交易日样本外预测结果 ===")
    print(oos_results.tail(5).round(4))

    # 3. 展示最后一日渲染出的 64x60 K线图像及样本外预测概率曲线
    visualize_sample_and_predictions(X_imgs[-1], oos_results)