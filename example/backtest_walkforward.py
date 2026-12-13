"""
离线 Walk-Forward 回测与多策略/多随机种子对比基准脚本。

使用本地历史 K 线数据（默认 binanace/future/klines_12h_all.csv，零网络请求），
严格按时间推进（无未来函数），支持：
  1. baseline_zscore: 复现原方案（滚动 Z-Score + DLinearForStock + lr=5e-5 + 每次重初始化）
  2. return_dlinear:  平稳对数收益率 + 通道独立 DLinear + 死区阈值 + 对称仓位 + 止损止盈/滑点风控
  3. return_dlinear_reuse: 在 return_dlinear 基础上保留权重每周期增量微调

运行方式（在项目根目录）:
    ./venv/bin/python example/backtest_walkforward.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dline.app import predict, set_seed, train_only
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_predictions_included_self,
    restore_return_predictions,
    stand_features,
)

ZSCORE_FEATURE_COLUMNS = [
    "openScaled",
    "highScaled",
    "lowScaled",
    "closeScaled",
    "volumeLogScaled",
]
PRICE_KEYS = {"open": 0, "high": 1, "low": 2, "close": 3}


@dataclass
class BacktestConfig:
    mode: str = "return_ridge"  # baseline_zscore | return_ridge | return_dlinear | return_dlinear_reuse
    csv_path: str = str(ROOT / "binanace/future/klines_12h_all.csv")
    limit: int = 800
    seq_len: int = 30
    pred_len: int = 3
    vol_window: int = 30
    init_epochs: int = 40
    per_epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    ridge_alpha: float = 10.0
    loss_type: str = "huber"
    notional: float = 100000.0
    fee_rate: float = 0.0005
    slippage_rate: float = 0.0002
    stop_loss_rate: float = 0.08
    take_profit_rate: float = 0.16
    use_sl_tp: bool = True
    signal_threshold: float = 0.004
    signal_mode: str = "minmax"  # minmax | horizon
    retrain_every: int = 1
    start_bar: int = 400
    seed: int = 38


def symmetric_order_qty(notional: float, price: float, sign: int, step: str = "0.0001") -> float:
    """对称向下截断仓位精度（避免负仓位使用 ROUND_FLOOR 多开一手的问题）。"""
    raw = Decimal(str(notional)) / Decimal(str(price))
    qty = float(raw.quantize(Decimal(step), rounding=ROUND_DOWN))
    return qty if sign > 0 else -qty


def signal_from_prediction(
    pred_closes: np.ndarray,
    quant: float,
    close_price: float,
    notional: float,
    threshold: float = 0.0,
    signal_mode: str = "minmax",
) -> float:
    if notional <= 0:
        return -quant if quant != 0 else 0.0

    if signal_mode == "horizon":
        target_close = float(pred_closes[-1])
        expected_ret = (target_close - close_price) / close_price
        if expected_ret > threshold:
            if quant < 0:
                return -quant + symmetric_order_qty(notional, close_price, sign=1)
            if quant == 0:
                return symmetric_order_qty(notional, close_price, sign=1)
            return 0.0
        if expected_ret < -threshold:
            if quant > 0:
                return -quant + symmetric_order_qty(notional, close_price, sign=-1)
            if quant == 0:
                return symmetric_order_qty(notional, close_price, sign=-1)
            return 0.0
        return 0.0

    min_close = float(np.min(pred_closes))
    max_close = float(np.max(pred_closes))
    upper_trigger = max_close * (1.0 + threshold)
    lower_trigger = min_close * (1.0 - threshold)

    if close_price > upper_trigger:
        if quant > 0:
            return -quant
        if quant == 0:
            return symmetric_order_qty(notional, close_price, sign=-1)
        return 0.0
    if close_price < lower_trigger:
        if quant == 0:
            return symmetric_order_qty(notional, close_price, sign=1)
        if quant < 0:
            return -quant
        return 0.0
    return 0.0


def run_single_backtest(df: pd.DataFrame, cfg: BacktestConfig) -> dict:
    set_seed(cfg.seed)
    cash = 0.0
    quant = 0.0
    entry_price = 0.0
    sl_price = None
    tp_price = None
    model = None
    trades = []
    equity_curve = []

    total_bars = len(df)
    start_bar = max(cfg.start_bar, cfg.limit)

    for idx in range(start_bar, total_bars):
        bar = df.iloc[idx]
        bar_date = bar["date"]
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])

        # 1. 盘中止损/止盈检查（先检查止损，保守处理同根 K 线双触情况）
        closed_by_risk = False
        if cfg.use_sl_tp and quant != 0:
            exit_px = None
            exit_reason = None
            if quant > 0:
                if sl_price is not None and bar_low <= sl_price:
                    exit_px = sl_price * (1.0 - cfg.slippage_rate)
                    exit_reason = "STOP_LOSS"
                elif tp_price is not None and bar_high >= tp_price:
                    exit_px = tp_price * (1.0 - cfg.slippage_rate)
                    exit_reason = "TAKE_PROFIT"
            else:
                if sl_price is not None and bar_high >= sl_price:
                    exit_px = sl_price * (1.0 + cfg.slippage_rate)
                    exit_reason = "STOP_LOSS"
                elif tp_price is not None and bar_low <= tp_price:
                    exit_px = tp_price * (1.0 + cfg.slippage_rate)
                    exit_reason = "TAKE_PROFIT"

            if exit_px is not None:
                fee = abs(quant) * exit_px * cfg.fee_rate
                cash += quant * exit_px - fee
                pnl = quant * (exit_px - entry_price) - abs(quant) * entry_price * cfg.fee_rate - fee
                trades.append({"date": bar_date, "profit": pnl, "reason": exit_reason})
                quant = 0.0
                entry_price = 0.0
                sl_price = None
                tp_price = None
                closed_by_risk = True

        # 2. 构造仅包含当前及历史窗口的数据切片
        window_df = df.iloc[idx - cfg.limit + 1 : idx + 1].copy().reset_index(drop=True)

        if cfg.mode == "baseline_zscore":
            raw_df = window_df.copy()
            stand_features(window_df, cfg.vol_window, include_time=False)
            data_np = window_df[ZSCORE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
            model = train_only(
                data=data_np,
                seq_len=cfg.seq_len,
                pred_len=cfg.pred_len,
                epochs=cfg.per_epochs,
                lr=cfg.lr,
                seed=cfg.seed,
                log=False,
                model_type="dlinear",
            )
            scaled_pred = predict(data_np[-cfg.seq_len :], model)
            restored = restore_predictions_included_self(
                scaled_pred, raw_df, cfg.vol_window, PRICE_KEYS
            )
            pred_closes = restored["close"]
        else:
            feat_df = build_return_features(window_df, vol_window=cfg.vol_window, include_time=False)
            data_np = feat_df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
            should_train = (model is None) or ((idx - start_bar) % cfg.retrain_every == 0)
            if should_train:
                if cfg.mode == "return_ridge":
                    model = train_only(
                        data=data_np,
                        seq_len=cfg.seq_len,
                        pred_len=cfg.pred_len,
                        seed=cfg.seed,
                        log=False,
                        model_type="ridge_linear",
                        alpha=cfg.ridge_alpha,
                    )
                else:
                    is_init = model is None
                    reuse = cfg.mode == "return_dlinear_reuse"
                    epochs = cfg.init_epochs if (is_init or not reuse) else cfg.per_epochs
                    model = train_only(
                        model=model if reuse else None,
                        data=data_np,
                        seq_len=cfg.seq_len,
                        pred_len=cfg.pred_len,
                        epochs=epochs,
                        batch_size=cfg.batch_size,
                        lr=cfg.lr,
                        seed=cfg.seed,
                        log=False,
                        model_type="channel_dlinear",
                        weight_decay=cfg.weight_decay,
                        loss_type=cfg.loss_type,
                        use_nlinear=False,
                        cross_channel=True,
                    )
            scaled_pred = predict(data_np[-cfg.seq_len :], model)
            restored = restore_return_predictions(scaled_pred, bar_close, close_feat_idx=3)
            pred_closes = restored["close"]

        # 3. 信号生成与模拟撮合（若刚被 SL/TP 强平，本根 K 线不再立刻反手开仓，避免同 bar 抖动）
        if not closed_by_risk:
            current_equity = max(cfg.notional + cash + quant * bar_close, 0.0)
            change_quant = signal_from_prediction(
                pred_closes=pred_closes,
                quant=quant,
                close_price=bar_close,
                notional=current_equity,
                threshold=cfg.signal_threshold,
                signal_mode=cfg.signal_mode,
            )
            if change_quant != 0:
                exec_price = bar_close * (1.0 + cfg.slippage_rate if change_quant > 0 else 1.0 - cfg.slippage_rate)
                fee = abs(change_quant) * exec_price * cfg.fee_rate
                if quant != 0:
                    closed_qty = min(abs(quant), abs(change_quant))
                    entry_fee = closed_qty * entry_price * cfg.fee_rate
                    exit_fee = closed_qty * exec_price * cfg.fee_rate
                    pnl = quant * (exec_price - entry_price) - entry_fee - exit_fee
                    trades.append({"date": bar_date, "profit": pnl, "reason": "SIGNAL"})
                cash -= change_quant * exec_price + fee
                quant += change_quant
                if abs(quant) < 1e-10:
                    quant = 0.0
                    entry_price = 0.0
                    sl_price = None
                    tp_price = None
                else:
                    entry_price = exec_price
                    if cfg.use_sl_tp:
                        if quant > 0:
                            sl_price = exec_price * (1.0 - cfg.stop_loss_rate)
                            tp_price = exec_price * (1.0 + cfg.take_profit_rate)
                        else:
                            sl_price = exec_price * (1.0 + cfg.stop_loss_rate)
                            tp_price = exec_price * (1.0 - cfg.take_profit_rate)

        equity = cfg.notional + cash + quant * bar_close
        equity_curve.append({"date": bar_date, "equity": equity, "close": bar_close, "quant": quant})

    eq_df = pd.DataFrame(equity_curve)
    eq_df["date"] = pd.to_datetime(eq_df["date"])
    total_days = max((eq_df["date"].iloc[-1] - eq_df["date"].iloc[0]).total_seconds() / 86400.0, 1e-6)
    step_hours = eq_df["date"].diff().dropna().dt.total_seconds().median() / 3600.0
    periods_per_year = (365.0 * 24.0) / step_hours if step_hours > 0 else 730.0

    final_equity = float(eq_df["equity"].iloc[-1])
    total_ret = final_equity / cfg.notional - 1.0
    cagr = (final_equity / cfg.notional) ** (365.0 / total_days) - 1.0 if final_equity > 0 else -1.0
    cum_max = eq_df["equity"].cummax()
    max_dd = float(abs(((eq_df["equity"] - cum_max) / cum_max).min()))
    rets = eq_df["equity"].pct_change().dropna()
    sharpe = float(np.sqrt(periods_per_year) * rets.mean() / rets.std()) if rets.std() > 0 else 0.0
    calmar = cagr / max_dd if max_dd > 0 else np.nan

    # 统计包含期末持仓在内的交易表现
    trades_df = pd.DataFrame(trades)
    win_rate = float((trades_df["profit"] > 0).mean()) if len(trades_df) > 0 else 0.0
    closed_pnl = float(trades_df["profit"].sum()) if len(trades_df) > 0 else 0.0

    start_close = float(eq_df["close"].iloc[0])
    end_close = float(eq_df["close"].iloc[-1])
    bh_ret = end_close / start_close - 1.0

    return {
        "seed": cfg.seed,
        "bars": len(eq_df),
        "days": total_days,
        "total_ret": total_ret,
        "cagr": cagr,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "trades": len(trades_df),
        "win_rate": win_rate,
        "closed_pnl": closed_pnl,
        "net_pnl": final_equity - cfg.notional,
        "bh_ret": bh_ret,
    }


def evaluate_suite(csv_path: str, seeds: list[int]):
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    configs = [
        (
            "baseline_zscore (原方案: limit=180, lr=5e-5, 无止损)",
            BacktestConfig(
                mode="baseline_zscore",
                csv_path=csv_path,
                limit=180,
                seq_len=30,
                pred_len=3,
                vol_window=30,
                per_epochs=15,
                lr=5e-5,
                use_sl_tp=False,
                slippage_rate=0.0,
                signal_threshold=0.0,
                start_bar=800,
            ),
        ),
        (
            "return_ridge (收益率+闭式岭回归+零随机方差+死区0.008, 含滑点手续费)",
            BacktestConfig(
                mode="return_ridge",
                csv_path=csv_path,
                limit=800,
                seq_len=30,
                pred_len=3,
                vol_window=30,
                ridge_alpha=10.0,
                use_sl_tp=False,
                slippage_rate=0.0002,
                signal_threshold=0.008,
                signal_mode="horizon",
                retrain_every=1,
                start_bar=800,
            ),
        ),
        (
            "return_ridge_sl (收益率+闭式岭回归+死区0.008+止损10%, 含滑点手续费)",
            BacktestConfig(
                mode="return_ridge",
                csv_path=csv_path,
                limit=800,
                seq_len=30,
                pred_len=3,
                vol_window=30,
                ridge_alpha=10.0,
                use_sl_tp=True,
                stop_loss_rate=0.10,
                take_profit_rate=1.0,
                slippage_rate=0.0002,
                signal_threshold=0.008,
                signal_mode="horizon",
                retrain_every=1,
                start_bar=800,
            ),
        ),
    ]

    for label, base_cfg in configs:
        print(f"\n=== {label} ===")
        rows = []
        for s in seeds:
            cfg = BacktestConfig(**{**base_cfg.__dict__, "seed": s})
            res = run_single_backtest(df, cfg)
            rows.append(res)
            print(
                f"  seed={s}: ret={res['total_ret']:+.2%}, maxDD={res['max_dd']:.2%}, "
                f"sharpe={res['sharpe']:.2f}, trades={res['trades']}, win={res['win_rate']:.1%}, "
                f"net_pnl={res['net_pnl']:+.0f}"
            )
        rdf = pd.DataFrame(rows)
        print(
            f"  >> 均值±标准差: ret={rdf['total_ret'].mean():+.2%} ± {rdf['total_ret'].std():.2%}, "
            f"maxDD={rdf['max_dd'].mean():.2%}, sharpe={rdf['sharpe'].mean():.2f} ± {rdf['sharpe'].std():.2f}, "
            f"Buy&Hold={rdf['bh_ret'].iloc[0]:+.2%}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线 Walk-Forward 多随机种子回测基准")
    parser.add_argument("--csv", default=str(ROOT / "binanace/future/klines_12h_all.csv"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[37, 38, 39, 40, 41])
    args = parser.parse_args()
    evaluate_suite(args.csv, args.seeds)
