import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader


class MovingAvgDecomp(nn.Module):
    """
    移动平均分解层：用于将股票序列分解为趋势分量和季节性（残差）分量
    """

    def __init__(self, kernel_size):
        super(MovingAvgDecomp, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x 维度: [Batch, Seq_Len, Channels]
        # 对序列两端进行填充，保持移动平均后长度不变
        front = x[:, 0:1, :].repeat(1, self.kernel_size // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_padded = torch.cat([front, x, end], dim=1)

        # 计算趋势分量
        trend = self.avg(x_padded.permute(0, 2, 1)).permute(0, 2, 1)
        # 原始数据减去趋势，得到季节性/残差分量
        seasonal = x - trend
        return seasonal, trend


class DLinearForStock(nn.Module):
    """
    针对股票优化的 DLinear 模型
    """

    def __init__(self, seq_len, pred_len, num_features):
        super(DLinearForStock, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len

        # 股票推荐使用较小的窗口，例如 5 或 9，捕捉短期趋势
        self.decomposition = MovingAvgDecomp(kernel_size=5)

        # 独立线性层分别处理两个分量
        self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        # x: [Batch, Seq_Len, Features]

        # --- 股票优化：NLinear 归一化操作 ---
        # 记录每个序列的最后一个值（基准价）
        seq_last = x[:, -1:, :]
        # 整体减去基准价，让输入序列在 0 附近波动，消除绝对价格漂移
        x = x - seq_last

        # --- 序列分解 ---
        seasonal_init, trend_init = self.decomposition(x)

        # 变换维度以适应 nn.Linear 的输入 (Batch, Features, Seq_Len)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)

        # --- 线性层预测 ---
        seasonal_output = self.Linear_Seasonal(seasonal_init)
        trend_output = self.Linear_Trend(trend_init)

        # --- 结果合并与反归一化 ---
        # 两个分量相加
        x_out = seasonal_output + trend_output  # [Batch, Features, Pred_Len]
        x_out = x_out.permute(0, 2, 1)  # [Batch, Pred_Len, Features]

        # 加上之前减去的基准价，还原到真实的股票价格维度
        x_out = x_out + seq_last

        return x_out


class ChannelSpecificDLinear(nn.Module):
    """
    通道独立 DLinear 模型：
    1) 为每个特征通道分配独立的时间投影权重，避免成交量与价格共用同一组线性系数；
    2) 支持关闭 NLinear 末值平移（当输入已是平稳对数收益率时，不做 x - seq_last）；
    3) 对趋势和季节分量加入可学习的通道独立映射，并可选交叉特征混合。
    """

    def __init__(self, seq_len, pred_len, num_features, kernel_size=5, use_nlinear=False, cross_channel=True):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.use_nlinear = use_nlinear
        self.cross_channel = cross_channel

        self.decomposition = MovingAvgDecomp(kernel_size=kernel_size)

        # 每个特征通道独立的线性层: weight [F, Pred_Len, Seq_Len], bias [F, Pred_Len]
        self.seasonal_weight = nn.Parameter(torch.zeros(num_features, pred_len, seq_len))
        self.seasonal_bias = nn.Parameter(torch.zeros(num_features, pred_len))
        self.trend_weight = nn.Parameter(torch.zeros(num_features, pred_len, seq_len))
        self.trend_bias = nn.Parameter(torch.zeros(num_features, pred_len))

        if cross_channel:
            self.channel_mix = nn.Linear(num_features, num_features)
            nn.init.eye_(self.channel_mix.weight)
            nn.init.zeros_(self.channel_mix.bias)

    def forward(self, x):
        # x: [Batch, Seq_Len, Features]
        if self.use_nlinear:
            seq_last = x[:, -1:, :]
            x = x - seq_last

        seasonal_init, trend_init = self.decomposition(x)
        # [B, L, F] -> [B, F, L]
        s = seasonal_init.permute(0, 2, 1)
        t = trend_init.permute(0, 2, 1)

        # bfl, fpl -> bfp
        s_out = torch.einsum("bfl,fpl->bfp", s, self.seasonal_weight) + self.seasonal_bias
        t_out = torch.einsum("bfl,fpl->bfp", t, self.trend_weight) + self.trend_bias

        x_out = (s_out + t_out).permute(0, 2, 1)  # [B, P, F]
        if self.cross_channel:
            x_out = self.channel_mix(x_out)
        if self.use_nlinear:
            x_out = x_out + seq_last
        return x_out


class RidgeLinearModel(nn.Module):
    """
    闭式岭回归线性时序模型：
    - 将输入窗口 [Batch, Seq_Len, Features] 展平后直接求解带 L2 正则的闭式最优解；
    - 消除小批量 SGD 随机洗牌方差（不同随机种子结果完全确定）；
    - 允许 OHLC 与成交量特征充分交叉，在平稳对数收益率空间避免滚动迭代不收敛问题。
    """

    def __init__(self, seq_len, pred_len, num_features, alpha=10.0):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features
        self.alpha = float(alpha)
        self.linear = nn.Linear(seq_len * num_features, pred_len * num_features)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    @torch.no_grad()
    def fit_closed_form(self, x_all: torch.Tensor, y_all: torch.Tensor):
        # x_all: [N, L, F], y_all: [N, P, F]
        n = x_all.shape[0]
        x_flat = x_all.reshape(n, -1).to(torch.float64)
        y_flat = y_all.reshape(n, -1).to(torch.float64)

        ones = torch.ones((n, 1), dtype=torch.float64, device=x_flat.device)
        xb = torch.cat([x_flat, ones], dim=1)
        xtx = xb.T @ xb
        reg = torch.eye(xtx.shape[0], dtype=torch.float64, device=xtx.device) * self.alpha
        reg[-1, -1] = 0.0  # 不惩罚截距项
        wb = torch.linalg.solve(xtx + reg, xb.T @ y_flat)  # [L*F + 1, P*F]

        self.linear.weight.copy_(wb[:-1].T.to(self.linear.weight.dtype))
        self.linear.bias.copy_(wb[-1].to(self.linear.bias.dtype))

    def forward(self, x):
        b = x.shape[0]
        out = self.linear(x.reshape(b, -1))
        return out.reshape(b, self.pred_len, self.num_features)


class StockDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        """
        data: numpy array, 形状为 (总天数, 特征数)
        """
        self.data = torch.tensor(data, dtype=torch.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        # 输入窗口：[index : index + seq_len]
        x = self.data[index : index + self.seq_len]
        # 预测窗口：[index + seq_len : index + seq_len + pred_len]
        y = self.data[index + self.seq_len : index + self.seq_len + self.pred_len]
        return x, y