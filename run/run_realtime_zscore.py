"""
实盘 12h 期货交易脚本（已修复 K 线收盘对齐、平仓误挂止损、条件单清理及精度对称问题）。

运行方式（在项目根目录）:
    # 干跑测试一次（不真实下单）:
    ./venv/bin/python run/run_realtime_zscore.py --once --dry-run
    # 实盘定时调度（UTC+8 08:01 与 20:01 执行，对应 Binance 12h K 线收盘后）:
    ./venv/bin/python run/run_realtime_zscore.py
"""
from __future__ import annotations

import argparse
from datetime import datetime
from decimal import Decimal, ROUND_DOWN
import logging
from pathlib import Path
import random
import sys
import time

import numpy as np
import schedule
import torch

ROOT = Path(__file__).resolve().parent.parent
DLINE_DIR = ROOT / "dline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DLINE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from binanace.future.account import get_position_amt
from binanace.future.future_klines import fetch_klines
from binanace.future.trade import (
    cancel_all_algo_open_orders,
    cancel_all_open_orders,
    new_algo_order,
    new_limit_order,
)
from dline.app import load_model, predict, save_model, train_only
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_predictions_included_self,
    restore_return_predictions,
    stand_features,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------- 参数配置 ----------
SYMBOL = "BTCUSDT"
INTERVAL = "12h"
STRATEGY_MODE = "return_ridge"    # 可选: "return_ridge" (推荐, 确定性闭式解) | "return_dlinear" | "zscore"
LIMIT = 800                       # 拉取足够样本避免小样本过拟合
SEQ_LEN = 30
WINDOW_SIZE = SEQ_LEN
PRED_LEN = 3
INIT_EPOCHS = 40
PER_EPOCHS = 5
LR = 1e-3
WEIGHT_DECAY = 1e-2
RIDGE_ALPHA = 10.0
NOTIONAL_USDT = Decimal("2000")
QTY_STEP = Decimal("0.001")
PRICE_PRECISION = 1               # BTCUSDT 期货 tick 精度为 0.1
SIGNAL_THRESHOLD = 0.008          # 死区阈值，过滤微弱噪声信号
STOP_MARKET_RATE = 0.10           # 尾部保护止损 10%
TAKE_PROFIT_RATE = 0.16
USE_TAKE_PROFIT = False           # 默认仅挂止损单；如需同时挂止盈可设为 True
ORDER_POLL_INTERVAL_SEC = 10
ORDER_POLL_MAX_RETRIES = 12       # 最多等待 120s 确认限价单成交
SEED = 38

LABEL = "future_rtz"
MODEL_NAME = f"{LIMIT}_{SEED}_{INTERVAL}_{SEQ_LEN}_{PRED_LEN}_{STRATEGY_MODE}_{LABEL}_model.pt"
MODEL_PATH = Path(__file__).parent / MODEL_NAME

ZSCORE_FEATURE_COLUMNS = [
    "openScaled",
    "highScaled",
    "lowScaled",
    "closeScaled",
    "volumeLogScaled",
]
PRICE_KEYS = {"open": 0, "high": 1, "low": 2, "close": 3}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def symmetric_order_qty(notional: Decimal, close_price: float, sign: int, step: Decimal = QTY_STEP) -> Decimal:
    """对称向下截断仓位精度（避免负数使用 ROUND_FLOOR 多开一手）。"""
    qty = (notional / Decimal(str(close_price))).quantize(step, rounding=ROUND_DOWN)
    return qty if sign > 0 else -qty


def state3(
    restored,
    quant,
    close_price,
    threshold: float = SIGNAL_THRESHOLD,
    notional: Decimal = NOTIONAL_USDT,
    signal_mode: str = "horizon",
) -> Decimal:
    """根据预测未来路径与当前收盘价生成仓位变动量。"""
    quant = Decimal(str(quant))
    pred_closes = restored["close"][:PRED_LEN]

    if signal_mode == "horizon":
        target_close = float(pred_closes[-1])
        expected_ret = (target_close - close_price) / close_price
        if expected_ret < -threshold:
            logger.info("Signal: SELL (expected_ret=%.4f%% < -%.4f%%)", expected_ret * 100, threshold * 100)
            if quant > 0:
                return -quant
            if quant == 0:
                return symmetric_order_qty(notional, close_price, sign=-1)
            return Decimal("0")
        if expected_ret > threshold:
            logger.info("Signal: BUY (expected_ret=%.4f%% > +%.4f%%)", expected_ret * 100, threshold * 100)
            if quant == 0:
                return symmetric_order_qty(notional, close_price, sign=1)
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
            return symmetric_order_qty(notional, close_price, sign=-1)
        return Decimal("0")

    if close_price < min_close * (1.0 - threshold):
        logger.info("Signal: BUY (close=%.2f < min_pred*(1-thr)=%.2f)", close_price, min_close * (1.0 - threshold))
        if quant == 0:
            return symmetric_order_qty(notional, close_price, sign=1)
        if quant < 0:
            return -quant
        return Decimal("0")

    logger.info("Signal: HOLD (close=%.2f within [%.2f, %.2f])", close_price, min_close, max_close)
    return Decimal("0")


def _wait_for_position_fill(
    symbol: str,
    prev_quant: Decimal,
    poll_fn=get_position_amt,
    sleep_fn=time.sleep,
    max_retries: int = ORDER_POLL_MAX_RETRIES,
    interval_sec: int = ORDER_POLL_INTERVAL_SEC,
) -> Decimal:
    """轮询确认限价单是否已触发持仓变动，避免盲等固定时长。"""
    latest = prev_quant
    for _ in range(max_retries):
        sleep_fn(interval_sec)
        latest = Decimal(str(poll_fn(symbol)))
        if latest != prev_quant:
            return latest
    return latest


def execute_trade_plan(
    symbol: str,
    quant: Decimal,
    change_quant: Decimal,
    close_price: float,
    *,
    dry_run: bool = False,
    cancel_open_fn=cancel_all_open_orders,
    cancel_algo_fn=cancel_all_algo_open_orders,
    limit_order_fn=new_limit_order,
    algo_order_fn=new_algo_order,
    get_pos_fn=get_position_amt,
    sleep_fn=time.sleep,
) -> dict:
    """执行下单、撤单与止损保护逻辑：
    - 仅在【新开仓】且确认实际持仓非零后才挂 STOP_MARKET；
    - 【平仓】后不再误挂反向止损单；
    - 下单前同步清理普通挂单与历史算法条件单；
    - 限价单超时未成交自动撤单，防止遗留挂单。
    """
    if change_quant == 0:
        logger.info("No trade action required (quant=%s).", quant)
        return {"action": "HOLD", "actual_quant": quant, "stop_placed": False}

    is_closing = quant != 0 and (quant + change_quant) == 0
    side = "SELL" if change_quant < 0 else "BUY"
    order_qty = float(abs(change_quant))
    order_price = round(float(close_price), PRICE_PRECISION)

    if dry_run:
        logger.info(
            "[DRY-RUN] %s %s qty=%s @ %.2f (closing=%s)",
            "CLOSE" if is_closing else "OPEN",
            side,
            order_qty,
            order_price,
            is_closing,
        )
        return {"action": "DRY_RUN", "side": side, "closing": is_closing, "stop_placed": False}

    # 1. 先清理遗留普通挂单和条件单
    cancel_open_fn(symbol)
    cancel_algo_fn(symbol)

    # 2. 发送限价单
    order_resp = limit_order_fn(symbol, side, order_qty, order_price)
    if order_resp is None:
        logger.error("Limit order failed for %s %s qty=%s @ %s", symbol, side, order_qty, order_price)
        return {"action": "ORDER_FAILED", "actual_quant": quant, "stop_placed": False}

    # 3. 轮询确认实际持仓变化
    actual_quant = _wait_for_position_fill(
        symbol,
        prev_quant=quant,
        poll_fn=get_pos_fn,
        sleep_fn=sleep_fn,
    )

    if actual_quant == quant:
        logger.warning("Order not filled within timeout; cancelling open orders for %s.", symbol)
        cancel_open_fn(symbol)
        return {"action": "UNFILLED_CANCELLED", "actual_quant": actual_quant, "stop_placed": False}

    # 4. 平仓场景：确认已平仓则直接结束，绝不挂反向止损单
    if is_closing or actual_quant == 0:
        logger.info("Position closed (prev=%s -> now=%s). Skipping stop order.", quant, actual_quant)
        return {"action": "CLOSED", "actual_quant": actual_quant, "stop_placed": False}

    # 5. 开仓场景：按实际持仓方向挂 STOP_MARKET 保护单
    if actual_quant > 0:
        stop_side = "SELL"
        stop_price = round(order_price * (1.0 - STOP_MARKET_RATE), PRICE_PRECISION)
        tp_price = round(order_price * (1.0 + TAKE_PROFIT_RATE), PRICE_PRECISION)
    else:
        stop_side = "BUY"
        stop_price = round(order_price * (1.0 + STOP_MARKET_RATE), PRICE_PRECISION)
        tp_price = round(order_price * (1.0 - TAKE_PROFIT_RATE), PRICE_PRECISION)

    algo_order_fn(symbol, "STOP_MARKET", stop_side, stop_price)
    if USE_TAKE_PROFIT:
        algo_order_fn(symbol, "TAKE_PROFIT_MARKET", stop_side, tp_price)

    logger.info(
        "Opened %s position=%s @ %.2f, placed STOP_MARKET %s @ %.2f",
        "LONG" if actual_quant > 0 else "SHORT",
        actual_quant,
        order_price,
        stop_side,
        stop_price,
    )
    return {"action": "OPENED", "actual_quant": actual_quant, "stop_placed": True, "stop_price": stop_price}


def _train_and_predict(kline_df):
    current_close = float(kline_df["close"].to_numpy()[-1])
    if STRATEGY_MODE == "return_ridge":
        feat_df = build_return_features(kline_df, vol_window=WINDOW_SIZE, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = train_only(
            data=data_np,
            seq_len=SEQ_LEN,
            pred_len=PRED_LEN,
            seed=SEED,
            log=True,
            model_type="ridge_linear",
            alpha=RIDGE_ALPHA,
        )
        save_model(
            model,
            str(MODEL_PATH),
            model_type="ridge_linear",
            model_kwargs={"alpha": RIDGE_ALPHA},
        )
        scaled_pred = predict(data_np[-SEQ_LEN:], model)
        restored = restore_return_predictions(scaled_pred, current_close, close_feat_idx=3)
        return restored, current_close

    if STRATEGY_MODE == "return_dlinear":
        feat_df = build_return_features(kline_df, vol_window=WINDOW_SIZE, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = None
        epochs = INIT_EPOCHS
        if MODEL_PATH.exists():
            try:
                model = load_model(str(MODEL_PATH))
                epochs = PER_EPOCHS
            except Exception as exc:
                logger.warning("Failed to load existing checkpoint %s (%s); retraining.", MODEL_PATH, exc)
                model = None

        model = train_only(
            model=model,
            data=data_np,
            seq_len=SEQ_LEN,
            pred_len=PRED_LEN,
            epochs=epochs,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            loss_type="huber",
            seed=SEED,
            log=True,
            model_type="channel_dlinear",
            use_nlinear=False,
            cross_channel=True,
        )
        save_model(
            model,
            str(MODEL_PATH),
            model_type="channel_dlinear",
            model_kwargs={"use_nlinear": False, "cross_channel": True},
        )
        scaled_pred = predict(data_np[-SEQ_LEN:], model)
        restored = restore_return_predictions(scaled_pred, current_close, close_feat_idx=3)
        return restored, current_close

    # 兼容旧 Z-Score 模式
    raw_data = kline_df.copy()
    stand_features(kline_df, WINDOW_SIZE, include_time=False)
    data_np = kline_df[ZSCORE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    model = train_only(
        data=data_np,
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        epochs=PER_EPOCHS,
        lr=LR,
        seed=SEED,
        log=False,
    )
    scaled_pred = predict(data_np[-SEQ_LEN:], model)
    restored = restore_predictions_included_self(scaled_pred, raw_data, WINDOW_SIZE, PRICE_KEYS)
    return restored, current_close


def dojob(dry_run: bool = False):
    kline_df = fetch_klines(
        symbol=SYMBOL,
        interval=INTERVAL,
        limit=LIMIT,
        end_time=int(datetime.utcnow().timestamp()) * 1000,
        only_closed=True,
    )
    if len(kline_df) < WINDOW_SIZE + SEQ_LEN + PRED_LEN:
        logger.error("Insufficient closed klines (%d rows); skipping cycle.", len(kline_df))
        return None

    restored, current_close = _train_and_predict(kline_df)
    quant = Decimal(str(get_position_amt(SYMBOL)))
    mode = "horizon" if STRATEGY_MODE in ("return_ridge", "return_dlinear") else "minmax"
    change_quant = state3(restored, quant, current_close, signal_mode=mode)

    return execute_trade_plan(
        symbol=SYMBOL,
        quant=quant,
        change_quant=change_quant,
        close_price=current_close,
        dry_run=dry_run,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BTCUSDT 12h 实盘/模拟交易调度")
    parser.add_argument("--once", action="store_true", help="立即执行一次并退出")
    parser.add_argument("--dry-run", action="store_true", help="干跑模式，不发送真实下单请求")
    args = parser.parse_args()

    if args.once:
        dojob(dry_run=args.dry_run)
    else:
        # 对应 Binance 12h 收盘时间 00:00 UTC / 12:00 UTC (UTC+8 08:01 / 20:01)
        schedule.every().day.at("08:01").do(dojob, dry_run=args.dry_run)
        schedule.every().day.at("20:01").do(dojob, dry_run=args.dry_run)
        logger.info("Scheduler started (mode=%s, dry_run=%s).", STRATEGY_MODE, args.dry_run)
        while True:
            schedule.run_pending()
            time.sleep(1)
