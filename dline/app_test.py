from datetime import datetime, timedelta
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # 无GUI后台渲染，防止阻塞训练
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from binanace.future.future_klines import fetch_klines
from dline.data_stand import stand_features, restore_predictions_included_self
from dline.dlineModel import DLinearForStock, StockDataset

def load_model(path, seq_len=30, pred_len=5, num_features=4, map_location=None):
    """
    从文件加载训练好的 DLinearForStock 模型。

    支持两种保存格式：
    - 完整 checkpoint：{"state_dict": ..., "seq_len": ..., "pred_len": ..., "num_features": ...}
    - 仅 state_dict
    """
    device = map_location if map_location is not None else "cpu"
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        seq_len = checkpoint.get("seq_len", seq_len)
        pred_len = checkpoint.get("pred_len", pred_len)
        num_features = checkpoint.get("num_features", num_features)
    else:
        state_dict = checkpoint

    model = DLinearForStock(seq_len=seq_len, pred_len=pred_len, num_features=num_features)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict(data, model):
    """
    使用已加载的模型对输入数据进行预测。

    Args:
        data: numpy 数组或 torch.Tensor，形状为 (seq_len, num_features) 或 (batch, seq_len, num_features)
        model: load_model 返回的 DLinearForStock 实例

    Returns:
        numpy 数组，形状为 (pred_len, num_features) 或 (batch, pred_len, num_features)
    """
    if isinstance(data, np.ndarray):
        tensor = torch.tensor(data, dtype=torch.float32)
    elif isinstance(data, torch.Tensor):
        tensor = data.float()
    else:
        raise TypeError("data 必须是 numpy.ndarray 或 torch.Tensor")

    single_sample = tensor.dim() == 2
    if single_sample:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() != 3:
        raise ValueError("data 形状应为 (seq_len, num_features) 或 (batch, seq_len, num_features)")

    if tensor.size(1) != model.seq_len:
        raise ValueError(f"输入序列长度应为 {model.seq_len}，实际为 {tensor.size(1)}")

    model.eval()
    with torch.no_grad():
        output = model(tensor)

    result = output.numpy()
    return result[0] if single_sample else result


def train_and_save(
    data,
    save_path,
    seq_len=30,
    pred_len=5,
    epochs=10,
    batch_size=32,
    lr=5e-5,
    log=True
):
    """
    训练 DLinearForStock 模型并保存到文件。

    Args:
        data: 训练数据，numpy 数组 (样本数, 特征数) 或 csv 文件路径
        save_path: 模型保存路径
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        epochs: 训练轮数
        batch_size: 批次大小
        lr: 学习率

    Returns:
        训练完成的 DLinearForStock 模型
    """
    if isinstance(data, str):
        data = np.loadtxt(data, delimiter=",", dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("data 形状应为 (样本数, 特征数)")

    num_features = data.shape[1]
    if len(data) < seq_len + pred_len:
        raise ValueError(f"训练数据长度不足，至少需要 {seq_len + pred_len} 条样本")

    dataset = StockDataset(data, seq_len, pred_len)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = DLinearForStock(seq_len=seq_len, pred_len=pred_len, num_features=num_features)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
    if log:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss / len(train_loader):.4f}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "seq_len": seq_len,
            "pred_len": pred_len,
            "num_features": num_features,
        },
        save_path,
    )
    model.eval()
    return model


def train_only(
        model=None,
        data=None,
        seq_len=30,
        pred_len=5,
        epochs=10,
        batch_size=32,
        lr=5e-5,
        log=True,
        writer=None  # <--- 新增：接收 TensorBoard writer
):
    if isinstance(data, str):
        data = np.loadtxt(data, delimiter=",", dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("data 形状应为 (样本数, 特征数)")

    num_features = data.shape[1]
    if len(data) < seq_len + pred_len:
        raise ValueError(f"训练数据长度不足，至少需要 {seq_len + pred_len} 条样本")

    dataset = StockDataset(data, seq_len, pred_len)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    if model is None:
        model = DLinearForStock(seq_len=seq_len, pred_len=pred_len, num_features=num_features)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        # <--- 新增：将当前 epoch 的平均 Loss 写入 TensorBoard
        if writer is not None:
            writer.add_scalar("0_Metrics/Train_Loss", avg_loss, global_step=epoch + 1)

    if log:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}")
    model.eval()
    return model


def train_only_with_model(model,
    data,
    seq_len=30,
    pred_len=5,
    epochs=10,
    batch_size=32,
    lr=5e-5,
    log=True
):
    """
    训练 DLinearForStock 模型并保存到文件。

    Args:
        data: 训练数据，numpy 数组 (样本数, 特征数) 或 csv 文件路径
        save_path: 模型保存路径
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        epochs: 训练轮数
        batch_size: 批次大小
        lr: 学习率

    Returns:
        训练完成的 DLinearForStock 模型
    """
    if isinstance(data, str):
        data = np.loadtxt(data, delimiter=",", dtype=np.float64)

    if data.ndim != 2:
        raise ValueError("data 形状应为 (样本数, 特征数)")
    if len(data) < seq_len + pred_len:
        raise ValueError(f"训练数据长度不足，至少需要 {seq_len + pred_len} 条样本")

    dataset = StockDataset(data, seq_len, pred_len)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
    if log:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss / len(train_loader):.4f}")
    model.eval()
    return model

def calculate(data,model,windowSize):
    preData=data[len(data)-windowSize:-1]
    preDataNp=preData[['openScaled','highScaled','lowScaled','closeScaled','dateMonthSin','dateMonthCos','dateDaySin','dateDayCos','volumeLogScaled']].to_numpy()
    preResultNp=predict(preDataNp,model)
    df=pd.DataFrame(preResultNp,columns=['openScaled','highScaled','lowScaled','closeScaled'])
    dataRes=pd.concat(data,df)
    return dataRes

def rollMeanAndStd(data,key,windowSize):
    data[key+'RollingMean']=data[key].rolling(window=windowSize,closed='left').mean()
    data[key+'RollingStd']=data[key].rolling(window=windowSize,closed='left').std()
def fillActualValue(data,key,num,windowSize):
    for i in range(num):
        rollMeanAndStd(data, key, windowSize)
        data[key][len(data)-num+i]=data[key+'Scaled'][len(data)-num+i]*(data[key+'RollingStd'][len(data)-num+i]+ 1e-8)+data[key+'RollingMean'][len(data)-num+i]
    return data

def tensor_to_figure(tensor_2d, title="Feature Map"):
    """将 (seq_len, num_features) 的二维时序张量转化为 Matplotlib 图像"""
    data = tensor_2d.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    for i in range(data.shape[1]):
        ax.plot(data[:, i], marker='o', label=f"Feat_{i}")
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Value")
    ax.legend(loc="upper right", fontsize="small")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


SYMBOL = "BTCUSDT"
INTERVAL = "12h"       # K 线周期: 1m, 5m, 1h, 1d 等
LIMIT = 180          # 拉取条数（Binance 单次最多 1000）
SEQ_LEN = 30
WINDOW_SIZE = SEQ_LEN      # 滚动 Z-Score 窗口# 输入序列长度（用过去 30 根 K 线）
PRED_LEN = 3          # 预测未来 5 根 K 线
PER_EPOCHS = 5000
SEED=34

FEATURE_COLUMNS = [
    "openScaled", "highScaled", "lowScaled", "closeScaled",
    "volumeLogScaled"
]
PRICE_KEYS = {"open": 0, "high": 1, "low": 2, "close": 3}
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if __name__ == '__main__':
    end_time = datetime(2022, 6, 19, 8, 0, 0)
    # 1. 初始化 TensorBoard Writer
    writer = SummaryWriter(log_dir=f"runs/{SYMBOL}_{INTERVAL}_{PER_EPOCHS}_{end_time}_seed{SEED}")

    # 用于存储 Hook 抓取的中间层输出
    intermediate_outputs = {}


    def get_hook(name):
        def hook(module, input, output):
            # 兼容返回值为 tuple 或单个 tensor 的模块（如 DLinear 的序列分解层）
            if isinstance(output, tuple):
                intermediate_outputs[name] = output[0].detach()
            else:
                intermediate_outputs[name] = output.detach()

        return hook


    num = 0
    right_num = 0
    error_num = 0
    kline_df = fetch_klines(symbol=SYMBOL, interval=INTERVAL, limit=LIMIT, end_time=int(end_time.timestamp()) * 1000)
    raw_data = kline_df.copy()
    stand_features(kline_df, WINDOW_SIZE)
    data_np = kline_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    train_data = data_np

    model = train_only(
        data=train_data,
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        epochs=PER_EPOCHS,
        log=True,
        writer=writer
    )

    # 2. 注册 Hook 监听所有子模块，并记录【模型结构图】
    hooks = []
    for name, module in model.named_children():
        hooks.append(module.register_forward_hook(get_hook(name)))

    dummy_input = torch.tensor(train_data[-SEQ_LEN:], dtype=torch.float32).unsqueeze(0)
    writer.add_graph(model, dummy_input)

    kline_df = raw_data.copy()
    print("init data", kline_df.tail(3))
    preData = data_np[-SEQ_LEN:]
    scaled_pred = predict(preData, model)  # 触发前向传播，自动刷新 intermediate_outputs

    input_tensor = torch.tensor(preData, dtype=torch.float32)
    fig_in = tensor_to_figure(input_tensor, title=f"Input Features (Step {num})")
    writer.add_figure("1_Input/Sequence_Plot", fig_in, global_step=num)
    plt.close(fig_in)

            # (B) 保存【中间层特征图】（DLinear 趋势项/季节项/线性层输出）
    for layer_name, feat_tensor in intermediate_outputs.items():
        if feat_tensor.dim() == 3:  # 形状为 (batch, seq_len, features)
            fig_feat = tensor_to_figure(feat_tensor[0], title=f"Layer: {layer_name} (Step {num})")
            writer.add_figure(f"2_Middle_Features/{layer_name}", fig_feat, global_step=num)
            plt.close(fig_feat)

            # (C) 保存【权重直方图】
    for param_name, param in model.named_parameters():
        writer.add_histogram(f"3_Weights/{param_name}", param, global_step=num)
    # 4. 清理 Hook 并关闭 TensorBoard
    for h in hooks:
        h.remove()
    writer.close()

    print(f'num is {num},right is {right_num},error is {error_num}')
    with open("output.txt", "a", encoding="utf-8") as f:
        f.write(
            f"seed:{SEED},SYMBOL:{SYMBOL},INTERNAL:{INTERVAL},LIMIT:{LIMIT},SEQ_LEN:{SEQ_LEN},PRE_LEN:{PRED_LEN},EPOCHS:{PER_EPOCHS},num:{num},right:{right_num},error:{error_num}\n")
