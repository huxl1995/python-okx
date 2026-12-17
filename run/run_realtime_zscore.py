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

from binanace.future.account import get_margin_balance, get_position_amt, get_position_info
from binanace.future.future_klines import fetch_klines
from binanace.future.trade import (
    cancel_all_algo_open_orders,
    cancel_all_open_orders,
    new_algo_order,
    new_limit_order,
)
from dline.app import load_model, predict, save_model, train_only
from dline.config import DEFAULT_CONFIG_PATH, StrategyConfig, load_strategy_config
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_predictions_included_self,
    restore_return_predictions,
    stand_features,
)
from dline.kelly import (
    append_kelly_trade,
    kelly_order_notional,
    load_kelly_history,
    load_open_position_state,
    save_open_position_state,
)
from dline.risk import (
    advance_trailing_risk_over_bars,
    check_close_breaches_trailing_stop,
    compute_initial_risk_state,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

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

# 实盘调度与持久化路径
ORDER_POLL_INTERVAL_SEC = CFG.order_poll_interval_sec
ORDER_POLL_MAX_RETRIES = CFG.order_poll_max_retries
SCHEDULE_TIMES = CFG.schedule_times              # 每日定时执行时刻列表 (UTC+8)
LABEL = CFG.live_label                           # 模型文件标识

def _runtime_paths(cfg: StrategyConfig):
    """根据当前配置生成模型权重与凯利交易记录文件路径。"""
    model_name = (
        f"{cfg.limit}_{cfg.seed}_{cfg.interval}_{cfg.seq_len}_{cfg.pred_len}_"
        f"{cfg.strategy_mode}_{cfg.live_label}_model.pt"
    )
    run_dir = Path(__file__).parent
    return (
        run_dir / model_name,
        run_dir / f"{cfg.symbol}_{cfg.interval}_{cfg.strategy_mode}_kelly_trades.csv",
        run_dir / f"{cfg.symbol}_{cfg.interval}_{cfg.strategy_mode}_open_state.json",
    )


MODEL_PATH, KELLY_HISTORY_PATH, KELLY_STATE_PATH = _runtime_paths(CFG)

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


def _place_protection_orders(
    symbol: str,
    signed_quant: Decimal,
    entry_price: float,
    *,
    stop_price: float | None,
    take_profit_price: float | None,
    cfg: StrategyConfig,
    algo_order_fn=new_algo_order,
    place_trailing_tp: bool = True,
) -> dict:
    """为当前持仓挂出 STOP_MARKET、可选 TAKE_PROFIT_MARKET 与币安原生 TRAILING_STOP_MARKET（移动止盈）。"""
    stop_side = "SELL" if signed_quant > 0 else "BUY"
    if stop_price is not None:
        algo_order_fn(symbol, "STOP_MARKET", stop_side, stop_price)
    if cfg.use_take_profit and take_profit_price is not None:
        algo_order_fn(symbol, "TAKE_PROFIT_MARKET", stop_side, take_profit_price)

    trailing_tp_placed = False
    ttp_activate_price = None
    if place_trailing_tp and cfg.use_trailing_take_profit and cfg.trailing_tp_callback_rate > 0:
        callback_pct = round(cfg.trailing_tp_callback_rate * 100.0, 1)
        if 0.1 <= callback_pct <= 5.0:
            raw_act = (
                entry_price * (1.0 + cfg.trailing_tp_activation_rate)
                if signed_quant > 0
                else entry_price * (1.0 - cfg.trailing_tp_activation_rate)
            )
            ttp_activate_price = round(raw_act, cfg.price_precision)
            algo_order_fn(
                symbol,
                "TRAILING_STOP_MARKET",
                stop_side,
                None,
                quantity=float(abs(signed_quant)),
                reduce_only="true",
                activate_price=ttp_activate_price,
                callback_rate=callback_pct,
            )
            trailing_tp_placed = True
        else:
            logger.warning(
                "trailing_tp_callback_rate=%.2f%% exceeds Binance TRAILING_STOP_MARKET [0.1%%, 5.0%%] limit; "
                "using 12h close-bar STOP_MARKET ratcheting instead.",
                callback_pct,
            )

    return {
        "stop_side": stop_side,
        "stop_price": stop_price,
        "take_profit_price": take_profit_price if cfg.use_take_profit else None,
        "trailing_tp_placed": trailing_tp_placed,
        "trailing_tp_activate_price": ttp_activate_price,
    }


def _sync_trailing_stop_on_exchange(
    symbol: str,
    signed_quant: Decimal,
    risk_state: dict,
    *,
    cfg: StrategyConfig,
    dry_run: bool = False,
    cancel_algo_fn=cancel_all_algo_open_orders,
    algo_order_fn=new_algo_order,
) -> dict:
    """持仓中检测到移动止损/止盈位收紧时，撤换交易所条件单并保持移动止盈保护。"""
    stop_price = risk_state.get("stop_price")
    entry_price = float(risk_state["entry_price"])
    tp_price = risk_state.get("take_profit_price")
    if dry_run:
        logger.info(
            "[DRY-RUN] Tighten trailing stop for %s pos=%s -> stop=%.2f (best=%.2f, ttp_active=%s)",
            symbol,
            signed_quant,
            stop_price or 0.0,
            risk_state.get("best_price", entry_price),
            risk_state.get("trailing_tp_active", False),
        )
        return {"action": "DRY_RUN_TRAILING_UPDATE", "stop_price": stop_price}

    cancel_algo_fn(symbol)
    # 若移动止盈已在 K 线级别激活并写入更高的 stop_price，无需再以原激活价重挂低位激活单
    keep_native_ttp = not bool(risk_state.get("trailing_tp_active", False))
    prot = _place_protection_orders(
        symbol,
        signed_quant,
        entry_price,
        stop_price=stop_price,
        take_profit_price=tp_price,
        cfg=cfg,
        algo_order_fn=algo_order_fn,
        place_trailing_tp=keep_native_ttp,
    )
    logger.info(
        "Updated trailing STOP_MARKET %s @ %.2f (best=%.2f, ttp_active=%s)",
        prot["stop_side"],
        stop_price or 0.0,
        risk_state.get("best_price", entry_price),
        risk_state.get("trailing_tp_active", False),
    )
    return {"action": "TRAILING_UPDATED", **prot}


def execute_trade_plan(
    symbol: str,
    quant: Decimal,
    change_quant: Decimal,
    close_price: float,
    *,
    dry_run: bool = False,
    cfg: StrategyConfig = CFG,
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
    order_price = round(float(close_price), cfg.price_precision)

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
        max_retries=cfg.order_poll_max_retries,
        interval_sec=cfg.order_poll_interval_sec,
    )

    if actual_quant == quant:
        logger.warning("Order not filled within timeout; cancelling open orders for %s.", symbol)
        cancel_open_fn(symbol)
        return {"action": "UNFILLED_CANCELLED", "actual_quant": actual_quant, "stop_placed": False}

    # 4. 平仓场景：确认已平仓则直接结束，绝不挂反向止损单
    if is_closing or actual_quant == 0:
        logger.info("Position closed (prev=%s -> now=%s). Skipping stop order.", quant, actual_quant)
        return {
            "action": "CLOSED",
            "actual_quant": actual_quant,
            "stop_placed": False,
            "order_price": order_price,
        }

    # 5. 开仓场景：按实际持仓方向挂 STOP_MARKET / 可选 TAKE_PROFIT_MARKET / 原生 TRAILING_STOP_MARKET
    if actual_quant > 0:
        stop_price = round(order_price * (1.0 - cfg.stop_market_rate), cfg.price_precision)
        tp_price = round(order_price * (1.0 + cfg.take_profit_rate), cfg.price_precision)
    else:
        stop_price = round(order_price * (1.0 + cfg.stop_market_rate), cfg.price_precision)
        tp_price = round(order_price * (1.0 - cfg.take_profit_rate), cfg.price_precision)

    prot = _place_protection_orders(
        symbol,
        actual_quant,
        order_price,
        stop_price=stop_price,
        take_profit_price=tp_price,
        cfg=cfg,
        algo_order_fn=algo_order_fn,
        place_trailing_tp=True,
    )

    logger.info(
        "Opened %s position=%s @ %.2f, placed STOP_MARKET %s @ %.2f%s",
        "LONG" if actual_quant > 0 else "SHORT",
        actual_quant,
        order_price,
        prot["stop_side"],
        stop_price,
        f", TRAILING_STOP_MARKET activate @ {prot['trailing_tp_activate_price']}" if prot["trailing_tp_placed"] else "",
    )
    return {
        "action": "OPENED",
        "actual_quant": actual_quant,
        "stop_placed": True,
        "stop_price": stop_price,
        "take_profit_price": prot["take_profit_price"],
        "trailing_tp_placed": prot["trailing_tp_placed"],
        "trailing_tp_activate_price": prot["trailing_tp_activate_price"],
        "order_price": order_price,
    }


def _train_and_predict(kline_df, cfg: StrategyConfig = CFG, model_path: Path = MODEL_PATH):
    current_close = float(kline_df["close"].to_numpy()[-1])
    if cfg.strategy_mode == "return_ridge":
        feat_df = build_return_features(kline_df, vol_window=cfg.window_size, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = train_only(
            data=data_np,
            seq_len=cfg.seq_len,
            pred_len=cfg.pred_len,
            seed=cfg.seed,
            log=True,
            model_type="ridge_linear",
            alpha=cfg.ridge_alpha,
        )
        save_model(
            model,
            str(model_path),
            model_type="ridge_linear",
            model_kwargs={"alpha": cfg.ridge_alpha},
        )
        scaled_pred = predict(data_np[-cfg.seq_len:], model)
        restored = restore_return_predictions(scaled_pred, current_close, close_feat_idx=3)
        return restored, current_close

    if cfg.strategy_mode == "return_dlinear":
        feat_df = build_return_features(kline_df, vol_window=cfg.window_size, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = None
        epochs = cfg.init_epochs
        if model_path.exists():
            try:
                model = load_model(str(model_path))
                epochs = cfg.per_epochs
            except Exception as exc:
                logger.warning("Failed to load existing checkpoint %s (%s); retraining.", model_path, exc)
                model = None

        model = train_only(
            model=model,
            data=data_np,
            seq_len=cfg.seq_len,
            pred_len=cfg.pred_len,
            epochs=epochs,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            loss_type="huber",
            seed=cfg.seed,
            log=True,
            model_type="channel_dlinear",
            use_nlinear=False,
            cross_channel=True,
        )
        save_model(
            model,
            str(model_path),
            model_type="channel_dlinear",
            model_kwargs={"use_nlinear": False, "cross_channel": True},
        )
        scaled_pred = predict(data_np[-cfg.seq_len:], model)
        restored = restore_return_predictions(scaled_pred, current_close, close_feat_idx=3)
        return restored, current_close

    # 兼容旧 Z-Score 模式
    raw_data = kline_df.copy()
    stand_features(kline_df, cfg.window_size, include_time=False)
    data_np = kline_df[ZSCORE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    model = train_only(
        data=data_np,
        seq_len=cfg.seq_len,
        pred_len=cfg.pred_len,
        epochs=cfg.per_epochs,
        lr=cfg.lr,
        seed=cfg.seed,
        log=False,
    )
    scaled_pred = predict(data_np[-cfg.seq_len:], model)
    restored = restore_predictions_included_self(scaled_pred, raw_data, cfg.window_size, PRICE_KEYS)
    return restored, current_close


def _record_closed_trade(
    open_state: dict,
    exit_price: float,
    bar_date: str,
    reason: str,
    history_path: Path = KELLY_HISTORY_PATH,
    fee_rate: float = TRADE_FEE_RATE,
):
    qty = abs(float(open_state["signed_qty"]))
    signed_qty = float(open_state["signed_qty"])
    entry_price = float(open_state["entry_price"])
    if qty <= 0 or entry_price <= 0:
        return None
    gross_profit = (exit_price - entry_price) * signed_qty
    fee = qty * (entry_price + exit_price) * fee_rate
    net_profit = gross_profit - fee
    return_pct = net_profit / (qty * entry_price)
    record = {
        "date": str(bar_date),
        "side": "LONG" if signed_qty > 0 else "SHORT",
        "qty": qty,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "gross_profit": gross_profit,
        "profit": net_profit,
        "return_pct": return_pct,
        "reason": reason,
    }
    append_kelly_trade(history_path, record)
    return record


def resolve_order_notional(
    *,
    use_kelly: bool = USE_KELLY,
    kelly_mode: str = KELLY_MODE,
    kelly_fraction: float = KELLY_FRACTION,
    kelly_lookback: int | None = KELLY_LOOKBACK,
    kelly_min_trades: int = KELLY_MIN_TRADES,
    kelly_default_fraction: float = KELLY_DEFAULT_FRACTION,
    kelly_min_fraction: float = KELLY_MIN_FRACTION,
    kelly_max_fraction: float = KELLY_MAX_FRACTION,
    use_live_balance: bool = KELLY_USE_LIVE_BALANCE,
    base_capital: Decimal = NOTIONAL_USDT,
    history_path: Path = KELLY_HISTORY_PATH,
    dry_run: bool = False,
    balance_fn=get_margin_balance,
) -> tuple[Decimal, object]:
    """计算本次下单名义金额（启用凯利公式时根据历史已平仓收益率和当前权益动态调整）。"""
    if not use_kelly:
        return base_capital, None

    history_df = load_kelly_history(history_path)
    realized_pnl = float(history_df["profit"].sum()) if not history_df.empty else 0.0
    equity = max(float(base_capital) + realized_pnl, 0.0)

    if use_live_balance and not dry_run:
        live_bal = balance_fn("USDT")
        if live_bal is not None and live_bal > 0:
            equity = live_bal

    trade_returns = history_df["return_pct"].tolist() if not history_df.empty else []
    order_notional, est = kelly_order_notional(
        equity,
        trade_returns,
        mode=kelly_mode,
        kelly_fraction=kelly_fraction,
        min_trades=kelly_min_trades,
        lookback=kelly_lookback,
        default_fraction=kelly_default_fraction,
        min_fraction=kelly_min_fraction,
        max_fraction=kelly_max_fraction,
    )
    logger.info(
        "[KELLY] mode=%s equity=%.2f samples=%d fallback=%s win=%.2f%% b=%.2f raw_k=%.4f applied=%.2f%% -> notional=%s",
        est.mode,
        equity,
        est.sample_count,
        est.used_fallback,
        est.win_rate * 100,
        est.payoff_ratio,
        est.raw_kelly,
        est.fraction * 100,
        order_notional,
    )
    return order_notional, est


def dojob(
    dry_run: bool = False,
    use_kelly: bool | None = None,
    kelly_mode: str | None = None,
    use_live_balance: bool | None = None,
    cfg: StrategyConfig = CFG,
):
    """单次收盘调度作业：拉取已收盘 K 线 -> 同步盘中平仓/移动止盈止损 -> 训练预测 -> 凯利仓位 -> 下单与挂单。"""
    model_path, kelly_history_path, kelly_state_path = _runtime_paths(cfg)
    effective_use_kelly = cfg.use_kelly if use_kelly is None else use_kelly
    effective_kelly_mode = cfg.kelly_mode if kelly_mode is None else kelly_mode
    effective_live_bal = cfg.use_live_balance if use_live_balance is None else use_live_balance
    track_risk_state = effective_use_kelly or cfg.use_trailing_stop or cfg.use_trailing_take_profit

    kline_df = fetch_klines(
        symbol=cfg.symbol,
        interval=cfg.interval,
        limit=cfg.limit,
        end_time=int(time.time() * 1000),
        only_closed=True,
    )
    if len(kline_df) < cfg.window_size + cfg.seq_len + cfg.pred_len:
        logger.error("Insufficient closed klines (%d rows); skipping cycle.", len(kline_df))
        return None

    restored, current_close = _train_and_predict(kline_df, cfg=cfg, model_path=model_path)
    pos_info = get_position_info(cfg.symbol)
    quant = Decimal(str(pos_info.get("position_amt", 0.0)))
    bar_date = str(kline_df["date"].iloc[-1])

    open_state = load_open_position_state(kelly_state_path)

    # 若盘中已被 STOP_MARKET / TRAILING_STOP_MARKET / TAKE_PROFIT_MARKET 或人工平仓，清理状态并记录凯利历史
    if open_state is not None and quant == 0 and not dry_run:
        est_exit = float(open_state.get("stop_price") or current_close)
        if effective_use_kelly:
            _record_closed_trade(
                open_state,
                est_exit,
                bar_date,
                reason="INTRABAR_CLOSE",
                history_path=kelly_history_path,
                fee_rate=cfg.trade_fee_rate,
            )
        save_open_position_state(kelly_state_path, None)
        open_state = None

    # 若当前有持仓且需要跟踪移动止盈止损：补建或按新收盘 K 线更新极值与收紧后的止损位
    trailing_breach = None
    trailing_tightened = False
    if quant != 0 and track_risk_state:
        if open_state is None or abs(float(open_state.get("signed_qty", 0.0)) - float(quant)) > 1e-9:
            fallback_entry = float(pos_info.get("entry_price") or current_close)
            open_state = compute_initial_risk_state(
                entry_price=fallback_entry,
                signed_qty=float(quant),
                stop_market_rate=cfg.stop_market_rate,
                take_profit_rate=cfg.take_profit_rate,
                use_take_profit=cfg.use_take_profit,
                use_trailing_stop=cfg.use_trailing_stop,
                trailing_stop_rate=cfg.trailing_stop_rate,
                use_trailing_take_profit=cfg.use_trailing_take_profit,
                trailing_tp_activation_rate=cfg.trailing_tp_activation_rate,
                trailing_tp_callback_rate=cfg.trailing_tp_callback_rate,
                price_precision=cfg.price_precision,
                bar_date=bar_date,
            )

        last_processed = open_state.get("last_trailing_bar_date")
        if last_processed:
            unprocessed_df = kline_df[kline_df["date"].astype(str) > str(last_processed)]
        else:
            unprocessed_df = kline_df.iloc[-1:]

        if not unprocessed_df.empty and (cfg.use_trailing_stop or cfg.use_trailing_take_profit):
            bars = [(float(r["high"]), float(r["low"])) for _, r in unprocessed_df.iterrows()]
            open_state, trailing_tightened = advance_trailing_risk_over_bars(
                open_state,
                bars,
                use_trailing_stop=cfg.use_trailing_stop,
                trailing_stop_rate=cfg.trailing_stop_rate,
                use_trailing_take_profit=cfg.use_trailing_take_profit,
                trailing_tp_activation_rate=cfg.trailing_tp_activation_rate,
                trailing_tp_callback_rate=cfg.trailing_tp_callback_rate,
                price_precision=cfg.price_precision,
            )
            open_state["last_trailing_bar_date"] = bar_date
            if not dry_run:
                save_open_position_state(kelly_state_path, open_state)

        trailing_breach = check_close_breaches_trailing_stop(open_state, current_close=current_close)

    order_notional, _ = resolve_order_notional(
        use_kelly=effective_use_kelly,
        kelly_mode=effective_kelly_mode,
        kelly_fraction=cfg.kelly_fraction,
        kelly_lookback=cfg.kelly_lookback,
        kelly_min_trades=cfg.kelly_min_trades,
        kelly_default_fraction=cfg.kelly_default_fraction,
        kelly_min_fraction=cfg.kelly_min_fraction,
        kelly_max_fraction=cfg.kelly_max_fraction,
        use_live_balance=effective_live_bal,
        base_capital=cfg.notional_usdt,
        history_path=kelly_history_path,
        dry_run=dry_run,
    )

    mode = "horizon" if cfg.strategy_mode in ("return_ridge", "return_dlinear") else "minmax"
    close_reason = "SIGNAL"
    if trailing_breach is not None and quant != 0:
        logger.info(
            "Trailing exit triggered at bar close (reason=%s, close=%.2f, stop_price=%.2f); closing %s.",
            trailing_breach.reason,
            current_close,
            open_state.get("stop_price") or 0.0,
            quant,
        )
        change_quant = -quant
        close_reason = trailing_breach.reason
    else:
        change_quant = state3(
            restored,
            quant,
            current_close,
            threshold=cfg.signal_threshold,
            notional=order_notional,
            signal_mode=mode,
            pred_len=cfg.pred_len,
            qty_step=cfg.qty_step,
        )

    plan_res = execute_trade_plan(
        symbol=cfg.symbol,
        quant=quant,
        change_quant=change_quant,
        close_price=current_close,
        dry_run=dry_run,
        cfg=cfg,
    )

    # 若继续持仓（change_quant == 0）且本周期收紧了移动止损/止盈位，则更新交易所条件单
    if quant != 0 and change_quant == 0 and trailing_tightened and open_state is not None:
        sync_res = _sync_trailing_stop_on_exchange(
            cfg.symbol,
            quant,
            open_state,
            cfg=cfg,
            dry_run=dry_run,
        )
        if isinstance(plan_res, dict):
            plan_res["trailing_sync"] = sync_res

    if track_risk_state and not dry_run and plan_res:
        action = plan_res.get("action")
        if action == "CLOSED":
            if effective_use_kelly and open_state is not None:
                _record_closed_trade(
                    open_state,
                    float(plan_res.get("order_price", current_close)),
                    bar_date,
                    reason=close_reason,
                    history_path=kelly_history_path,
                    fee_rate=cfg.trade_fee_rate,
                )
            save_open_position_state(kelly_state_path, None)
        elif action == "OPENED":
            actual_q = float(plan_res["actual_quant"])
            new_state = compute_initial_risk_state(
                entry_price=float(plan_res.get("order_price", current_close)),
                signed_qty=actual_q,
                stop_market_rate=cfg.stop_market_rate,
                take_profit_rate=cfg.take_profit_rate,
                use_take_profit=cfg.use_take_profit,
                use_trailing_stop=cfg.use_trailing_stop,
                trailing_stop_rate=cfg.trailing_stop_rate,
                use_trailing_take_profit=cfg.use_trailing_take_profit,
                trailing_tp_activation_rate=cfg.trailing_tp_activation_rate,
                trailing_tp_callback_rate=cfg.trailing_tp_callback_rate,
                price_precision=cfg.price_precision,
                bar_date=bar_date,
            )
            new_state["last_trailing_bar_date"] = bar_date
            new_state["trailing_tp_algo_placed"] = bool(plan_res.get("trailing_tp_placed", False))
            save_open_position_state(kelly_state_path, new_state)

    return plan_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BTCUSDT 12h 实盘/模拟交易调度")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="TOML 配置文件路径（默认 config/strategy.toml）")
    parser.add_argument("--once", action="store_true", help="立即执行一次并退出")
    parser.add_argument("--dry-run", action="store_true", help="干跑模式，不发送真实下单请求")
    parser.add_argument("--no-kelly", action="store_true", help="禁用凯利公式，改用固定 NOTIONAL_USDT")
    parser.add_argument("--kelly-mode", choices=["trading", "classic"], default=None, help="覆盖配置文件中的凯利模式")
    parser.add_argument("--live-balance", action="store_true", default=None, help="从交易所账户读取实时保证金权益")
    args = parser.parse_args()

    runtime_cfg = load_strategy_config(args.config)
    random.seed(runtime_cfg.seed)
    np.random.seed(runtime_cfg.seed)
    torch.manual_seed(runtime_cfg.seed)

    use_kelly_flag = False if args.no_kelly else runtime_cfg.use_kelly
    kelly_mode_flag = args.kelly_mode or runtime_cfg.kelly_mode
    live_balance_flag = runtime_cfg.use_live_balance if args.live_balance is None else args.live_balance

    if args.once:
        dojob(
            dry_run=args.dry_run,
            use_kelly=use_kelly_flag,
            kelly_mode=kelly_mode_flag,
            use_live_balance=live_balance_flag,
            cfg=runtime_cfg,
        )
    else:
        for t in runtime_cfg.schedule_times:
            schedule.every().day.at(t).do(
                dojob,
                dry_run=args.dry_run,
                use_kelly=use_kelly_flag,
                kelly_mode=kelly_mode_flag,
                use_live_balance=live_balance_flag,
                cfg=runtime_cfg,
            )
        logger.info(
            "Scheduler started (config=%s, mode=%s, times=%s, dry_run=%s, use_kelly=%s, kelly_mode=%s).",
            runtime_cfg.config_path,
            runtime_cfg.strategy_mode,
            runtime_cfg.schedule_times,
            args.dry_run,
            use_kelly_flag,
            kelly_mode_flag,
        )
        while True:
            schedule.run_pending()
            time.sleep(1)
