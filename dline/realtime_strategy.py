"""实盘与历史模拟共享的策略核心。

仅负责配置默认值、数量/信号计算及模型训练预测；不依赖 run/example
入口，不执行下单、调度或模型文件读写。持久化由调用方回调负责。
"""
from __future__ import annotations

from decimal import Decimal
import logging

import numpy as np
import pandas as pd

from dline.app import predict, train_only
from dline.config import DEFAULT_CONFIG_PATH, load_strategy_config
from dline.execution import order_quantity
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_predictions_included_self,
    restore_return_predictions,
    stand_features,
)

# 保持原策略信号日志的 logger 名称，避免改变既有日志过滤配置。
logger = logging.getLogger("run.run_realtime_zscore")

# ---------- 从统一配置文件 (config/strategy.toml) 加载策略与交易参数 ----------
CFG = load_strategy_config(DEFAULT_CONFIG_PATH)

# 市场与样本窗口配置
SYMBOL = CFG.symbol                              # 交易对标的，如 BTCUSDT
INTERVAL = CFG.interval                          # K 线周期，如 12h
LIMIT = CFG.limit                                # 拉取/训练历史 K 线总条数

# 模型结构与训练参数
STRATEGY_MODE = CFG.strategy_mode                # 策略模式: return_ridge | return_dlinear | zscore
SEQ_LEN = CFG.seq_len                            # 输入序列长度（回看 K 线根数）
WINDOW_SIZE = CFG.window_size                    # 滚动标准化/波动率窗口大小
PRED_LEN = CFG.pred_len                          # 预测未来 K 线根数
INIT_EPOCHS = CFG.init_epochs                    # 首次训练轮数 (return_dlinear)
PER_EPOCHS = CFG.per_epochs                      # 每周期增量训练轮数
LR = CFG.lr                                      # 学习率
WEIGHT_DECAY = CFG.weight_decay                  # AdamW 权重衰减
RIDGE_ALPHA = CFG.ridge_alpha                    # 岭回归正则化强度 alpha
SEED = CFG.seed                                  # 随机种子

# 下单精度与风控阈值
NOTIONAL_USDT = CFG.notional_usdt                # 固定下单名义金额 / 凯利初始本金 (USDT)
QTY_STEP = CFG.qty_step                          # 合约下单数量最小步长
PRICE_PRECISION = CFG.price_precision            # 合约下单价格小数精度
SIGNAL_THRESHOLD = CFG.signal_threshold          # 信号死区阈值（过滤微小波动）
STOP_MARKET_RATE = CFG.stop_market_rate          # 开仓后初始止损比例
TAKE_PROFIT_RATE = CFG.take_profit_rate          # 固定止盈比例（仅 use_take_profit=True 时生效）
USE_TAKE_PROFIT = CFG.use_take_profit            # 是否挂固定止盈单
USE_TRAILING_STOP = CFG.use_trailing_stop        # 是否启用移动止损
TRAILING_STOP_RATE = CFG.trailing_stop_rate      # 移动止损回撤比例
USE_TRAILING_TAKE_PROFIT = CFG.use_trailing_take_profit  # 是否启用移动止盈
TRAILING_TP_ACTIVATION_RATE = CFG.trailing_tp_activation_rate
TRAILING_TP_CALLBACK_RATE = CFG.trailing_tp_callback_rate
TRADE_FEE_RATE = CFG.trade_fee_rate              # 单边吃单手续费率

# 凯利公式仓位管理参数
USE_KELLY = CFG.use_kelly                        # 是否启用凯利公式动态计算每次开仓金额
KELLY_MODE = CFG.kelly_mode                      # trading (按实际盈亏幅度) | classic (二元凯利)
KELLY_FRACTION = CFG.kelly_fraction              # 分数凯利系数（0.5 = 半凯利）
KELLY_LOOKBACK = CFG.kelly_lookback              # 滚动统计最近 N 笔平仓（None 表示全部）
KELLY_MIN_TRADES = CFG.kelly_min_trades          # 最小样本阈值（不足时用默认比例预热）
KELLY_DEFAULT_FRACTION = CFG.kelly_default_fraction
KELLY_MIN_FRACTION = CFG.kelly_min_fraction      # 凯利仓位下限
KELLY_MAX_FRACTION = CFG.kelly_max_fraction      # 凯利仓位上限
KELLY_USE_LIVE_BALANCE = CFG.use_live_balance    # True 时读取账户总保证金余额作为权益


ZSCORE_FEATURE_COLUMNS = [
    "openScaled",
    "highScaled",
    "lowScaled",
    "closeScaled",
    "volumeLogScaled",
]
PRICE_KEYS = {"open": 0, "high": 1, "low": 2, "close": 3}


def symmetric_order_qty(notional: Decimal, close_price: float, sign: int, step: Decimal = QTY_STEP) -> Decimal:
    """对称向下截断仓位精度（避免负数使用 ROUND_FLOOR 多开一手）。"""
    return order_quantity(notional, close_price, sign, step)


def state3(
    restored,
    quant,
    close_price,
    threshold: float = SIGNAL_THRESHOLD,
    notional: Decimal = NOTIONAL_USDT,
    signal_mode: str = "horizon",
    pred_len: int = PRED_LEN,
    qty_step: Decimal = QTY_STEP,
) -> Decimal:
    """根据预测未来路径与当前收盘价生成仓位变动量。"""
    quant = Decimal(str(quant))
    pred_closes = restored["close"][:pred_len]

    if signal_mode == "horizon":
        target_close = float(pred_closes[-1])
        expected_ret = (target_close - close_price) / close_price
        if expected_ret < -threshold:
            logger.info("Signal: SELL (expected_ret=%.4f%% < -%.4f%%)", expected_ret * 100, threshold * 100)
            if quant > 0:
                return -quant
            if quant == 0:
                return symmetric_order_qty(notional, close_price, sign=-1, step=qty_step)
            return Decimal("0")
        if expected_ret > threshold:
            logger.info("Signal: BUY (expected_ret=%.4f%% > +%.4f%%)", expected_ret * 100, threshold * 100)
            if quant == 0:
                return symmetric_order_qty(notional, close_price, sign=1, step=qty_step)
            if quant < 0:
                return -quant
            return Decimal("0")
        logger.info("Signal: HOLD (expected_ret=%.4f%% within ±%.4f%%)", expected_ret * 100, threshold * 100)
        return Decimal("0")

    min_close = float(min(pred_closes))
    max_close = float(max(pred_closes))

    if close_price > max_close * (1.0 + threshold):
        logger.info("Signal: SELL (close=%.2f > max_pred*(1+thr)=%.2f)", close_price, max_close * (1.0 + threshold))
        if quant > 0:
            return -quant
        if quant == 0:
            return symmetric_order_qty(notional, close_price, sign=-1, step=qty_step)
        return Decimal("0")

    if close_price < min_close * (1.0 - threshold):
        logger.info("Signal: BUY (close=%.2f < min_pred*(1-thr)=%.2f)", close_price, min_close * (1.0 - threshold))
        if quant == 0:
            return symmetric_order_qty(notional, close_price, sign=1, step=qty_step)
        if quant < 0:
            return -quant
        return Decimal("0")

    logger.info("Signal: HOLD (close=%.2f within [%.2f, %.2f])", close_price, min_close, max_close)
    return Decimal("0")


def predict_from_window(
    kline_df: pd.DataFrame,
    *,
    strategy_mode: str = STRATEGY_MODE,
    model_state=None,
    seq_len: int = SEQ_LEN,
    window_size: int = WINDOW_SIZE,
    pred_len: int = PRED_LEN,
    ridge_alpha: float = RIDGE_ALPHA,
    init_epochs: int = INIT_EPOCHS,
    per_epochs: int = PER_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    seed: int = SEED,
    log: bool = False,
    copy_input: bool = True,
    on_model_trained=None,
):
    """共享的特征构建、训练与价格预测流程。

    默认复制输入、仅在内存中运行，供历史模拟使用。实盘传入
    copy_input=False 以保留旧 zscore 分支原地修改 DataFrame 的行为。
    on_model_trained(model) 在收益率模型训练后、预测前调用，允许实盘
    保存检查点；旧 zscore 模式不调用该回调，也不复用 model_state。
    """
    work_df = kline_df.copy().reset_index(drop=True) if copy_input else kline_df
    current_close = float(work_df["close"].to_numpy()[-1])

    if strategy_mode == "return_ridge":
        feat_df = build_return_features(work_df, vol_window=window_size, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = train_only(
            data=data_np,
            seq_len=seq_len,
            pred_len=pred_len,
            seed=seed,
            log=log,
            model_type="ridge_linear",
            alpha=ridge_alpha,
        )
        if on_model_trained is not None:
            on_model_trained(model)
        scaled_pred = predict(data_np[-seq_len:], model)
        restored = restore_return_predictions(scaled_pred, current_close, close_feat_idx=3)
        return restored, current_close, model

    if strategy_mode == "return_dlinear":
        feat_df = build_return_features(work_df, vol_window=window_size, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        epochs = init_epochs if model_state is None else per_epochs
        model = train_only(
            model=model_state,
            data=data_np,
            seq_len=seq_len,
            pred_len=pred_len,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            loss_type="huber",
            seed=seed,
            log=log,
            model_type="channel_dlinear",
            use_nlinear=False,
            cross_channel=True,
        )
        if on_model_trained is not None:
            on_model_trained(model)
        scaled_pred = predict(data_np[-seq_len:], model)
        restored = restore_return_predictions(scaled_pred, current_close, close_feat_idx=3)
        return restored, current_close, model

    # 兼容旧 Z-Score 模式
    raw_data = work_df.copy()
    stand_features(work_df, window_size, include_time=False)
    data_np = work_df[ZSCORE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    model = train_only(
        data=data_np,
        seq_len=seq_len,
        pred_len=pred_len,
        epochs=per_epochs,
        lr=lr,
        seed=seed,
        log=False,
    )
    scaled_pred = predict(data_np[-seq_len:], model)
    restored = restore_predictions_included_self(scaled_pred, raw_data, window_size, PRICE_KEYS)
    return restored, current_close, model


