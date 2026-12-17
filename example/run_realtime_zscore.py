"""
历史模拟回测脚本：与 run/run_realtime_zscore.py 使用完全一致的策略配置、特征构建、
模型训练预测、信号生成及止损风控逻辑在历史 K 线数据上进行逐根 K 线滚动模拟。

运行方式（在项目根目录）:
    # 默认使用本地历史数据 binanace/future/klines_12h_all.csv 跑全样本（含 800 根预热）:
    ./venv/bin/python example/run_realtime_zscore.py

    # 指定时间区间与名义本金:
    ./venv/bin/python example/run_realtime_zscore.py --start "2026-01-20 00:00:00" --notional 2000

    # 使用 Binance API 拉取历史数据（需联网）:
    ./venv/bin/python example/run_realtime_zscore.py --source api --start "2026-06-01 00:00:00" --end "2026-12-08 00:00:00"
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from decimal import Decimal
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DLINE_DIR = ROOT / "dline"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DLINE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from binanace.future.future_klines import fetch_klines
from dline.app import predict, set_seed, train_only
from dline.config import DEFAULT_CONFIG_PATH, StrategyConfig, load_strategy_config
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_predictions_included_self,
    restore_return_predictions,
    stand_features,
)
from dline.kelly import kelly_order_notional
from dline.risk import (
    check_carried_risk_exit,
    check_close_breaches_trailing_stop,
    compute_initial_risk_state,
    update_trailing_risk_state,
)
from run.run_realtime_zscore import (
    CFG,
    INIT_EPOCHS,
    INTERVAL,
    KELLY_DEFAULT_FRACTION,
    KELLY_FRACTION,
    KELLY_LOOKBACK,
    KELLY_MAX_FRACTION,
    KELLY_MIN_FRACTION,
    KELLY_MIN_TRADES,
    KELLY_MODE,
    LIMIT,
    LR,
    NOTIONAL_USDT,
    PER_EPOCHS,
    PRED_LEN,
    PRICE_KEYS,
    PRICE_PRECISION,
    QTY_STEP,
    RIDGE_ALPHA,
    SEED,
    SEQ_LEN,
    SIGNAL_THRESHOLD,
    STOP_MARKET_RATE,
    STRATEGY_MODE,
    SYMBOL,
    TAKE_PROFIT_RATE,
    TRADE_FEE_RATE,
    TRAILING_STOP_RATE,
    TRAILING_TP_ACTIVATION_RATE,
    TRAILING_TP_CALLBACK_RATE,
    USE_KELLY,
    USE_TAKE_PROFIT,
    USE_TRAILING_STOP,
    USE_TRAILING_TAKE_PROFIT,
    WEIGHT_DECAY,
    WINDOW_SIZE,
    ZSCORE_FEATURE_COLUMNS,
    state3,
)

# 回测默认配置（均从 config/strategy.toml 的 [simulation] 与 [trading] 段读取）
DEFAULT_SOURCE = CFG.sim_source                  # 默认数据源: "csv" | "api"
DEFAULT_CSV_PATH = CFG.sim_csv_path              # 默认本地历史 K 线 CSV 路径
DEFAULT_OUTPUT_DIR = CFG.sim_output_dir          # 回测结果输出目录
LABEL = CFG.sim_label                            # 回测文件名前缀标识
DEFAULT_SAVE_CSV = CFG.sim_save_csv              # 默认是否保存输出 CSV
DEFAULT_VERBOSE = CFG.sim_verbose                # 默认是否逐 K 线打印日志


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
):
    """与 run/run_realtime_zscore.py `_train_and_predict` 完全一致的训练与预测流程（内存态运行）。"""
    work_df = kline_df.copy().reset_index(drop=True)
    current_close = float(work_df["close"].to_numpy()[-1])

    if strategy_mode == "return_ridge":
        feat_df = build_return_features(work_df, vol_window=window_size, include_time=False)
        data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = train_only(
            data=data_np,
            seq_len=seq_len,
            pred_len=pred_len,
            seed=seed,
            log=False,
            model_type="ridge_linear",
            alpha=ridge_alpha,
        )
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
            log=False,
            model_type="channel_dlinear",
            use_nlinear=False,
            cross_channel=True,
        )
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


def load_historical_klines(
    *,
    source: str = "csv",
    csv_path: Path | str = DEFAULT_CSV_PATH,
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    limit: int = LIMIT,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """加载历史 K 线并返回 `(full_df, sim_start_idx)`，确保 `sim_start_idx` 之前至少有 `limit` 根样本。"""
    if source == "csv":
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    elif source == "api":
        end_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp.utcnow().tz_localize(None)
        start_dt = pd.to_datetime(start_date) if start_date else (end_dt - timedelta(hours=12 * 200))
        warmup_start_dt = start_dt - timedelta(hours=12 * limit)
        chunks = []
        cursor = end_dt
        while cursor >= warmup_start_dt:
            chunk = fetch_klines(
                symbol=symbol,
                interval=interval,
                limit=min(1000, limit + 200),
                end_time=int(cursor.timestamp() * 1000),
                only_closed=True,
            )
            if chunk.empty:
                break
            chunks.append(chunk)
            earliest = pd.to_datetime(chunk["date"].iloc[0])
            if earliest <= warmup_start_dt:
                break
            cursor = earliest - timedelta(hours=12)
            time.sleep(0.1)
        if not chunks:
            raise RuntimeError("未能从 Binance API 拉取到历史 K 线数据")
        df = pd.concat(chunks, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported data source: {source}")

    if end_date is not None:
        end_ts = pd.to_datetime(end_date)
        df = df[df["date"] <= end_ts].reset_index(drop=True)

    if len(df) < limit:
        raise ValueError(f"历史数据仅有 {len(df)} 根 K 线，不足 LIMIT={limit} 所需最小预热窗口。")

    min_start_idx = limit - 1
    if start_date is not None:
        start_ts = pd.to_datetime(start_date)
        matches = df.index[df["date"] >= start_ts].tolist()
        if not matches:
            raise ValueError(f"起始时间 {start_date} 晚于数据最后时间 {df['date'].iloc[-1]}")
        sim_start_idx = max(matches[0], min_start_idx)
    else:
        sim_start_idx = min_start_idx

    return df, sim_start_idx


def _check_intrabar_risk_order(
    bar_high: float,
    bar_low: float,
    quant: Decimal,
    stop_market_price: Decimal | None,
    take_profit_price: Decimal | None,
    use_take_profit: bool,
) -> tuple[Decimal | None, str | None]:
    """检查盘中是否触发交易所 STOP_MARKET / TAKE_PROFIT_MARKET 条件单。"""
    if quant == 0:
        return None, None

    if quant > 0:
        if stop_market_price is not None and Decimal(str(bar_low)) <= stop_market_price:
            return stop_market_price, "STOP_MARKET"
        if use_take_profit and take_profit_price is not None and Decimal(str(bar_high)) >= take_profit_price:
            return take_profit_price, "TAKE_PROFIT_MARKET"
    else:
        if stop_market_price is not None and Decimal(str(bar_high)) >= stop_market_price:
            return stop_market_price, "STOP_MARKET"
        if use_take_profit and take_profit_price is not None and Decimal(str(bar_low)) <= take_profit_price:
            return take_profit_price, "TAKE_PROFIT_MARKET"

    return None, None


def compute_summary_metrics(
    money_df: pd.DataFrame,
    trade_df: pd.DataFrame,
    initial_capital: float,
    start_close: float,
    end_close: float,
) -> dict:
    """计算与 example/sharp_rate.py 一致的绩效统计指标。"""
    df = money_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    df["equity"] = initial_capital + df["clear_money"].astype(float)
    df["period_return"] = df["equity"].pct_change()

    total_days = max((df["date"].iloc[-1] - df["date"].iloc[0]).total_seconds() / 86400.0, 1e-6)
    step_hours = df["date"].diff().dropna().dt.total_seconds().median() / 3600.0
    periods_per_year = (365.0 * 24.0) / step_hours if step_hours > 0 else 730.0

    final_equity = float(df["equity"].iloc[-1])
    total_return = (final_equity / initial_capital) - 1.0
    annual_return = (1.0 + total_return) ** (365.0 / total_days) - 1.0 if final_equity > 0 else -1.0

    cum_max = df["equity"].cummax()
    drawdown = (df["equity"] - cum_max) / cum_max
    max_drawdown = float(abs(drawdown.min()))

    rets = df["period_return"].dropna()
    std = rets.std()
    sharpe = float(np.sqrt(periods_per_year) * (rets.mean() / std)) if std > 0 else 0.0
    calmar = float(annual_return / max_drawdown) if max_drawdown > 0 else float("nan")

    n_trades = len(trade_df)
    win_rate = float((trade_df["profit"] > 0).mean()) if n_trades > 0 else 0.0
    stop_count = int((trade_df["reason"] == "STOP_MARKET").sum()) if n_trades > 0 else 0
    tp_count = int((trade_df["reason"] == "TAKE_PROFIT_MARKET").sum()) if n_trades > 0 else 0
    tsl_count = int((trade_df["reason"] == "TRAILING_STOP").sum()) if n_trades > 0 else 0
    ttp_count = int((trade_df["reason"] == "TRAILING_TAKE_PROFIT").sum()) if n_trades > 0 else 0
    bh_ret = end_close / start_close - 1.0

    return {
        "bars": len(df),
        "days": total_days,
        "periods_per_year": periods_per_year,
        "gross_pnl": float(df["money"].astype(float).iloc[-1]),
        "net_pnl": float(df["clear_money"].astype(float).iloc[-1]),
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "calmar": calmar,
        "trades": n_trades,
        "win_rate": win_rate,
        "stop_count": stop_count,
        "tp_count": tp_count,
        "trailing_stop_count": tsl_count,
        "trailing_tp_count": ttp_count,
        "bh_ret": bh_ret,
    }


def simBTC(
    *,
    source: str = DEFAULT_SOURCE,
    csv_path: Path | str = DEFAULT_CSV_PATH,
    start_date: str | None = None,
    end_date: str | None = None,
    symbol: str = SYMBOL,
    interval: str = INTERVAL,
    strategy_mode: str = STRATEGY_MODE,
    limit: int = LIMIT,
    seq_len: int = SEQ_LEN,
    window_size: int = WINDOW_SIZE,
    pred_len: int = PRED_LEN,
    ridge_alpha: float = RIDGE_ALPHA,
    init_epochs: int = INIT_EPOCHS,
    per_epochs: int = PER_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    signal_threshold: float = SIGNAL_THRESHOLD,
    notional_usdt: Decimal = NOTIONAL_USDT,
    qty_step: Decimal = QTY_STEP,
    use_kelly: bool = USE_KELLY,
    kelly_mode: str = KELLY_MODE,
    kelly_fraction: float = KELLY_FRACTION,
    kelly_lookback: int | None = KELLY_LOOKBACK,
    kelly_min_trades: int = KELLY_MIN_TRADES,
    kelly_default_fraction: float = KELLY_DEFAULT_FRACTION,
    kelly_min_fraction: float = KELLY_MIN_FRACTION,
    kelly_max_fraction: float = KELLY_MAX_FRACTION,
    stop_market_rate: float = STOP_MARKET_RATE,
    take_profit_rate: float = TAKE_PROFIT_RATE,
    use_take_profit: bool = USE_TAKE_PROFIT,
    use_trailing_stop: bool = USE_TRAILING_STOP,
    trailing_stop_rate: float = TRAILING_STOP_RATE,
    use_trailing_take_profit: bool = USE_TRAILING_TAKE_PROFIT,
    trailing_tp_activation_rate: float = TRAILING_TP_ACTIVATION_RATE,
    trailing_tp_callback_rate: float = TRAILING_TP_CALLBACK_RATE,
    price_precision: int = PRICE_PRECISION,
    trade_fee_rate: float = TRADE_FEE_RATE,
    seed: int = SEED,
    output_dir: Path | str | None = DEFAULT_OUTPUT_DIR,
    label: str = LABEL,
    save_csv: bool = DEFAULT_SAVE_CSV,
    verbose: bool = DEFAULT_VERBOSE,
) -> dict:
    """按 run/run_realtime_zscore.py 完全一致的实盘规则在历史数据上回放仿真。"""
    set_seed(seed)
    logging.getLogger("run.run_realtime_zscore").setLevel(logging.INFO if verbose else logging.WARNING)

    df, sim_start_idx = load_historical_klines(
        source=source,
        csv_path=csv_path,
        symbol=symbol,
        interval=interval,
        limit=limit,
        start_date=start_date,
        end_date=end_date,
    )

    if len(df) - sim_start_idx < 1:
        raise ValueError("回测区间内没有可执行的 K 线")

    signal_mode = "horizon" if strategy_mode in ("return_ridge", "return_dlinear") else "minmax"
    fee_rate_dec = Decimal(str(trade_fee_rate))

    money = Decimal("0")
    clear_money = Decimal("0")
    quant = Decimal("0")
    entry_price: Decimal | None = None
    risk_state: dict | None = None
    model_state = None
    entry_kelly_fraction = 1.0

    money_list = []
    control_history = []
    trade_history = []

    kelly_desc = (
        f"ON(mode={kelly_mode}, scale={kelly_fraction}, lb={kelly_lookback}, cap=[{kelly_min_fraction},{kelly_max_fraction}])"
        if use_kelly
        else "OFF(fixed)"
    )
    tsl_desc = f"ON({trailing_stop_rate:.1%})" if use_trailing_stop else "OFF"
    ttp_desc = (
        f"ON(act={trailing_tp_activation_rate:.1%}, cb={trailing_tp_callback_rate:.1%})"
        if use_trailing_take_profit
        else "OFF"
    )
    print(
        f"开始历史模拟: mode={strategy_mode}, signal_mode={signal_mode}, limit={limit}, "
        f"threshold={signal_threshold}, capital={notional_usdt} USDT, kelly={kelly_desc}, "
        f"stop_loss={stop_market_rate:.1%}, use_tp={use_take_profit}, "
        f"trailing_sl={tsl_desc}, trailing_tp={ttp_desc}, bars={sim_start_idx}..{len(df)-1} "
        f"({df['date'].iloc[sim_start_idx]} -> {df['date'].iloc[-1]})"
    )

    def _close_position_by_risk(exit_px_float: float, reason: str, bar_date_val) -> Decimal:
        nonlocal quant, entry_price, risk_state, money, clear_money
        stop_exec_dec = Decimal(str(round(exit_px_float, price_precision)))
        chg_q = -quant
        gross_profit = (stop_exec_dec - entry_price) * quant
        entry_fee = abs(quant) * entry_price * fee_rate_dec
        exit_fee = abs(chg_q) * stop_exec_dec * fee_rate_dec
        net_profit = gross_profit - entry_fee - exit_fee

        money -= chg_q * stop_exec_dec
        if chg_q < 0:
            clear_money -= chg_q * (Decimal("1") - fee_rate_dec) * stop_exec_dec
        else:
            clear_money -= chg_q * (Decimal("1") + fee_rate_dec) * stop_exec_dec

        trade_notional = float(abs(quant) * entry_price)
        return_pct = float(net_profit) / trade_notional if trade_notional > 0 else 0.0
        trade_history.append({
            "date": bar_date_val,
            "side": "LONG" if quant > 0 else "SHORT",
            "qty": float(abs(quant)),
            "entry_price": float(entry_price),
            "exit_price": float(stop_exec_dec),
            "gross_profit": float(gross_profit),
            "profit": float(net_profit),
            "return_pct": return_pct,
            "kelly_fraction": entry_kelly_fraction,
            "reason": reason,
        })

        quant = Decimal("0")
        entry_price = None
        risk_state = None
        return chg_q

    for num, idx in enumerate(range(sim_start_idx, len(df))):
        window_df = df.iloc[idx - limit + 1 : idx + 1].copy().reset_index(drop=True)
        bar = window_df.iloc[-1]
        bar_date = bar["date"]
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        current_close_dec = Decimal(str(bar_close))

        # 1. 盘中检查已生效的 STOP_MARKET / 移动止损 / 移动止盈 / TAKE_PROFIT_MARKET 是否触发
        stop_change_quant = Decimal("0")
        risk_exit = check_carried_risk_exit(
            risk_state,
            bar_high=bar_high,
            bar_low=bar_low,
            use_take_profit=use_take_profit,
        )
        if risk_exit is not None and quant != 0:
            stop_change_quant = _close_position_by_risk(risk_exit.exit_price, risk_exit.reason, bar_date)
        elif quant != 0 and risk_state is not None and (use_trailing_stop or use_trailing_take_profit):
            # 1b. 若盘中未触及上一根延续的风控位，按当前 K 线极值单调收紧移动止损/移动止盈，并在收盘击穿时直接平仓
            risk_state, _ = update_trailing_risk_state(
                risk_state,
                bar_high=bar_high,
                bar_low=bar_low,
                use_trailing_stop=use_trailing_stop,
                trailing_stop_rate=trailing_stop_rate,
                use_trailing_take_profit=use_trailing_take_profit,
                trailing_tp_activation_rate=trailing_tp_activation_rate,
                trailing_tp_callback_rate=trailing_tp_callback_rate,
                price_precision=price_precision,
            )
            close_breach = check_close_breaches_trailing_stop(risk_state, current_close=bar_close)
            if close_breach is not None:
                stop_change_quant = _close_position_by_risk(bar_close, close_breach.reason, bar_date)

        # 2. 收盘调度等价逻辑：特征构建 + 训练预测 + 凯利金额计算 + state3 信号
        restored, current_close, model_state = predict_from_window(
            window_df,
            strategy_mode=strategy_mode,
            model_state=model_state,
            seq_len=seq_len,
            window_size=window_size,
            pred_len=pred_len,
            ridge_alpha=ridge_alpha,
            init_epochs=init_epochs,
            per_epochs=per_epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        current_equity = max(notional_usdt + clear_money + quant * current_close_dec, Decimal("0"))
        if use_kelly:
            closed_returns = [t["return_pct"] for t in trade_history]
            bar_notional, kelly_est = kelly_order_notional(
                current_equity,
                closed_returns,
                mode=kelly_mode,
                kelly_fraction=kelly_fraction,
                min_trades=kelly_min_trades,
                lookback=kelly_lookback,
                default_fraction=kelly_default_fraction,
                min_fraction=kelly_min_fraction,
                max_fraction=kelly_max_fraction,
            )
            bar_kelly_frac = kelly_est.fraction
        else:
            bar_notional = notional_usdt
            bar_kelly_frac = 1.0

        change_quant = state3(
            restored,
            quant,
            current_close,
            threshold=signal_threshold,
            notional=bar_notional,
            signal_mode=signal_mode,
            pred_len=pred_len,
            qty_step=qty_step,
        )

        # 3. 模拟 execute_trade_plan 下单与条件单维护
        order_price = Decimal(str(round(current_close, price_precision)))
        if change_quant != 0:
            prev_quant = quant
            is_closing = prev_quant != 0 and (prev_quant + change_quant) == 0

            if prev_quant != 0:
                closed_qty = min(abs(prev_quant), abs(change_quant))
                gross_profit = (order_price - entry_price) * (closed_qty if prev_quant > 0 else -closed_qty)
                entry_fee = closed_qty * entry_price * fee_rate_dec
                exit_fee = closed_qty * order_price * fee_rate_dec
                net_profit = gross_profit - entry_fee - exit_fee
                trade_notional = float(closed_qty * entry_price)
                return_pct = float(net_profit) / trade_notional if trade_notional > 0 else 0.0
                trade_history.append({
                    "date": bar_date,
                    "side": "LONG" if prev_quant > 0 else "SHORT",
                    "qty": float(closed_qty),
                    "entry_price": float(entry_price),
                    "exit_price": float(order_price),
                    "gross_profit": float(gross_profit),
                    "profit": float(net_profit),
                    "return_pct": return_pct,
                    "kelly_fraction": entry_kelly_fraction,
                    "reason": "SIGNAL",
                })

            money -= change_quant * order_price
            if change_quant < 0:
                clear_money -= change_quant * (Decimal("1") - fee_rate_dec) * order_price
            else:
                clear_money -= change_quant * (Decimal("1") + fee_rate_dec) * order_price

            quant = prev_quant + change_quant
            if is_closing or quant == 0:
                # 与 run/run_realtime_zscore.py 一致：平仓后清空保护单，绝不挂反向止损单
                quant = Decimal("0")
                entry_price = None
                risk_state = None
            else:
                entry_price = order_price
                entry_kelly_fraction = bar_kelly_frac
                risk_state = compute_initial_risk_state(
                    entry_price=float(order_price),
                    signed_qty=float(quant),
                    stop_market_rate=stop_market_rate,
                    take_profit_rate=take_profit_rate,
                    use_take_profit=use_take_profit,
                    use_trailing_stop=use_trailing_stop,
                    trailing_stop_rate=trailing_stop_rate,
                    use_trailing_take_profit=use_trailing_take_profit,
                    trailing_tp_activation_rate=trailing_tp_activation_rate,
                    trailing_tp_callback_rate=trailing_tp_callback_rate,
                    price_precision=price_precision,
                    bar_date=str(bar_date),
                )

        total_money = money + quant * current_close_dec
        total_clear_money = clear_money + quant * current_close_dec

        if verbose or change_quant != 0 or stop_change_quant != 0:
            print(
                f"num={num}, date={bar_date}, stop={stop_change_quant}, change={change_quant}, "
                f"quant={quant}, notional={bar_notional:.2f}(k={bar_kelly_frac:.2f}), "
                f"close={current_close:.1f}, money={total_money:.2f}, clear_money={total_clear_money:.2f}"
            )

        control_history.append({
            "date": bar_date,
            "stop_change": float(stop_change_quant),
            "change": float(change_quant),
            "quant": float(quant),
            "notional": float(bar_notional),
            "kelly_fraction": float(bar_kelly_frac),
            "open": bar_open,
            "high": bar_high,
            "low": bar_low,
            "close": bar_close,
        })
        money_list.append({
            "date": bar_date,
            "money": str(total_money),
            "clear_money": str(total_clear_money),
        })

    control_df = pd.DataFrame(control_history)
    money_df = pd.DataFrame(money_list)
    trade_df = pd.DataFrame(trade_history)

    if save_csv and output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        kelly_tag = f"kelly_{kelly_mode}" if use_kelly else "fixed"
        prefix = f"{limit}_{seed}_{interval}_{seq_len}_{pred_len}_{strategy_mode}_{kelly_tag}_{trade_fee_rate}_{label}"
        control_df.to_csv(out_dir / f"{prefix}_change_history.csv", index=False)
        money_df.to_csv(out_dir / f"{prefix}_money.csv", index=False)
        trade_df.to_csv(out_dir / f"{prefix}_trade_history.csv", index=False)
        print(f"结果已保存至 {out_dir / f'{prefix}_*.csv'}")

    metrics = compute_summary_metrics(
        money_df=money_df,
        trade_df=trade_df,
        initial_capital=float(notional_usdt),
        start_close=float(df["close"].iloc[sim_start_idx]),
        end_close=float(df["close"].iloc[-1]),
    )

    print(
        f"\n=== 回测汇总 ({strategy_mode} | { 'Kelly:' + kelly_mode if use_kelly else 'Fixed Notional' }) ===\n"
        f"区间: {df['date'].iloc[sim_start_idx]} -> {df['date'].iloc[-1]} ({metrics['bars']} bars, {metrics['days']:.1f} 天)\n"
        f"初始本金: {float(notional_usdt):.2f} USDT | 毛盈利: {metrics['gross_pnl']:+.2f} | 净盈利(扣费): {metrics['net_pnl']:+.2f}\n"
        f"累计收益率: {metrics['total_return']:+.2%} | 年化收益率: {metrics['annual_return']:+.2%} | Buy&Hold: {metrics['bh_ret']:+.2%}\n"
        f"最大回撤: {metrics['max_drawdown']:.2%} | 夏普比率: {metrics['sharpe']:.2f} | 卡玛比率: {metrics['calmar']:.2f}\n"
        f"平仓交易次数: {metrics['trades']} "
        f"(固定止损 {metrics['stop_count']} / 移动止损 {metrics['trailing_stop_count']} / "
        f"固定止盈 {metrics['tp_count']} / 移动止盈 {metrics['trailing_tp_count']}) | 胜率: {metrics['win_rate']:.1%}"
    )

    return {
        "metrics": metrics,
        "money_df": money_df,
        "control_df": control_df,
        "trade_df": trade_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="与 run/run_realtime_zscore.py 同策略的历史回测模拟（默认参数读取自 config/strategy.toml）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="TOML 配置文件路径")
    parser.add_argument("--source", choices=["csv", "api"], default=None, help="覆盖配置文件中的数据源")
    parser.add_argument("--csv", default=None, help="覆盖配置文件中的本地历史 K 线 CSV 路径")
    parser.add_argument("--start", default=None, help="模拟开始时间，例如 '2026-01-20 00:00:00'")
    parser.add_argument("--end", default=None, help="模拟结束时间，例如 '2026-12-13 00:00:00'")
    parser.add_argument("--mode", choices=["return_ridge", "return_dlinear", "zscore"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--notional", type=str, default=None, help="初始本金（固定模式下为每笔名义金额）")
    parser.add_argument("--no-kelly", action="store_true", help="禁用凯利公式，使用固定 --notional 下单")
    parser.add_argument("--kelly-mode", choices=["trading", "classic"], default=None)
    parser.add_argument("--kelly-fraction", type=float, default=None, help="凯利缩放系数（0.5 为半凯利）")
    parser.add_argument("--kelly-lookback", type=int, default=None, help="凯利统计滚动平仓样本数（<=0 表示全样本）")
    parser.add_argument("--kelly-max", type=float, default=None, help="单次投入占总权益最大比例")
    parser.add_argument("--stop-loss", type=float, default=None)
    parser.add_argument("--use-tp", action="store_true", default=None)
    parser.add_argument("--trailing-stop", action=argparse.BooleanOptionalAction, default=None, help="开关移动止损")
    parser.add_argument("--trailing-stop-rate", type=float, default=None, help="移动止损回撤比例")
    parser.add_argument("--trailing-tp", action=argparse.BooleanOptionalAction, default=None, help="开关移动止盈")
    parser.add_argument("--trailing-tp-act", type=float, default=None, help="移动止盈激活涨幅阈值")
    parser.add_argument("--trailing-tp-cb", type=float, default=None, help="移动止盈回撤平仓比例")
    parser.add_argument("--no-save", action="store_true", help="不写输出 CSV 文件")
    parser.add_argument("--verbose", action="store_true", default=None, help="打印每根 K 线详细日志")
    args = parser.parse_args()

    runtime_cfg = load_strategy_config(args.config)
    kelly_lookback = runtime_cfg.kelly_lookback
    if args.kelly_lookback is not None:
        kelly_lookback = args.kelly_lookback if args.kelly_lookback > 0 else None

    simBTC(
        source=args.source or runtime_cfg.sim_source,
        csv_path=args.csv or runtime_cfg.sim_csv_path,
        start_date=args.start,
        end_date=args.end,
        symbol=runtime_cfg.symbol,
        interval=runtime_cfg.interval,
        strategy_mode=args.mode or runtime_cfg.strategy_mode,
        limit=args.limit if args.limit is not None else runtime_cfg.limit,
        seq_len=runtime_cfg.seq_len,
        window_size=runtime_cfg.window_size,
        pred_len=runtime_cfg.pred_len,
        ridge_alpha=runtime_cfg.ridge_alpha,
        init_epochs=runtime_cfg.init_epochs,
        per_epochs=runtime_cfg.per_epochs,
        lr=runtime_cfg.lr,
        weight_decay=runtime_cfg.weight_decay,
        signal_threshold=args.threshold if args.threshold is not None else runtime_cfg.signal_threshold,
        notional_usdt=Decimal(args.notional) if args.notional is not None else runtime_cfg.notional_usdt,
        qty_step=runtime_cfg.qty_step,
        use_kelly=False if args.no_kelly else runtime_cfg.use_kelly,
        kelly_mode=args.kelly_mode or runtime_cfg.kelly_mode,
        kelly_fraction=args.kelly_fraction if args.kelly_fraction is not None else runtime_cfg.kelly_fraction,
        kelly_lookback=kelly_lookback,
        kelly_min_trades=runtime_cfg.kelly_min_trades,
        kelly_default_fraction=runtime_cfg.kelly_default_fraction,
        kelly_min_fraction=runtime_cfg.kelly_min_fraction,
        kelly_max_fraction=args.kelly_max if args.kelly_max is not None else runtime_cfg.kelly_max_fraction,
        stop_market_rate=args.stop_loss if args.stop_loss is not None else runtime_cfg.stop_market_rate,
        take_profit_rate=runtime_cfg.take_profit_rate,
        use_take_profit=runtime_cfg.use_take_profit if args.use_tp is None else args.use_tp,
        use_trailing_stop=runtime_cfg.use_trailing_stop if args.trailing_stop is None else args.trailing_stop,
        trailing_stop_rate=(
            args.trailing_stop_rate if args.trailing_stop_rate is not None else runtime_cfg.trailing_stop_rate
        ),
        use_trailing_take_profit=(
            runtime_cfg.use_trailing_take_profit if args.trailing_tp is None else args.trailing_tp
        ),
        trailing_tp_activation_rate=(
            args.trailing_tp_act if args.trailing_tp_act is not None else runtime_cfg.trailing_tp_activation_rate
        ),
        trailing_tp_callback_rate=(
            args.trailing_tp_cb if args.trailing_tp_cb is not None else runtime_cfg.trailing_tp_callback_rate
        ),
        price_precision=runtime_cfg.price_precision,
        trade_fee_rate=runtime_cfg.trade_fee_rate,
        seed=runtime_cfg.seed,
        output_dir=runtime_cfg.sim_output_dir,
        label=runtime_cfg.sim_label,
        save_csv=False if args.no_save else runtime_cfg.sim_save_csv,
        verbose=runtime_cfg.sim_verbose if args.verbose is None else args.verbose,
    )
