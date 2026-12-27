from dataclasses import replace
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dline.app import load_model, predict, save_model, train_only
from dline.config import DEFAULT_CONFIG_PATH, load_strategy_config
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_return_predictions,
    stand_features,
)
from dline.dlineModel import ChannelSpecificDLinear, RidgeLinearModel
from dline.kelly import (
    append_kelly_trade,
    compute_kelly_fraction,
    kelly_order_notional,
    load_kelly_history,
    load_open_position_state,
)
from dline.risk import (
    advance_trailing_risk_over_bars,
    check_carried_risk_exit,
    check_close_breaches_trailing_stop,
    compute_initial_risk_state,
    update_trailing_risk_state,
)
from dline.stand import CSNStand, Type
try:
    from example.backtest_walkforward import BacktestConfig, run_single_backtest
except ModuleNotFoundError as exc:
    if exc.name != "example.backtest_walkforward":
        raise
    BacktestConfig = run_single_backtest = None
from example.run_realtime_zscore import predict_from_window, simBTC
import run.run_realtime_zscore as live_runner
from run.run_realtime_zscore import execute_trade_plan, state3, symmetric_order_qty


def _make_sample_klines(n=120, start_price=50000.0):
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=n, freq="12h")
    rets = rng.normal(0.0, 0.015, size=n)
    closes = start_price * np.exp(np.cumsum(rets))
    opens = np.roll(closes, 1)
    opens[0] = start_price
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.01, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.01, size=n))
    vols = rng.uniform(1000.0, 5000.0, size=n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


class TestFeaturePipeline(unittest.TestCase):
    def test_csn_stand_periods(self):
        df = pd.DataFrame({"date": pd.to_datetime(["2026-01-05 12:00:00", "2026-01-06 00:00:00"])})
        CSNStand(df, Type.HOUR, "date")
        # 12:00 / 24h -> sin(pi)=0, cos(pi)=-1
        self.assertAlmostEqual(df["dateHourSin"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(df["dateHourCos"].iloc[0], -1.0, places=6)
        CSNStand(df, Type.DAY, "date")
        # dayofweek 0 (Mon) -> sin(0)=0, cos(0)=1; dayofweek 1 -> 2*pi/7
        self.assertAlmostEqual(df["dateDaySin"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(df["dateDaySin"].iloc[1], np.sin(2 * np.pi / 7.0), places=6)

    def test_return_features_causal_no_leakage(self):
        df1 = _make_sample_klines(80)
        df2 = df1.copy()
        # 篡改最后一行未来数据，不应影响前面历史行的特征
        df2.loc[len(df2) - 1, "close"] *= 2.0
        df2.loc[len(df2) - 1, "volume"] *= 5.0

        f1 = build_return_features(df1, vol_window=30)
        f2 = build_return_features(df2, vol_window=30)
        self.assertEqual(len(f1), 80 - 30)
        np.testing.assert_allclose(
            f1[RETURN_FEATURE_COLUMNS].iloc[:-1].to_numpy(),
            f2[RETURN_FEATURE_COLUMNS].iloc[:-1].to_numpy(),
            rtol=1e-7,
            atol=1e-7,
        )
        self.assertFalse(f1[RETURN_FEATURE_COLUMNS].isna().any().any())

    def test_restore_return_predictions(self):
        preds = np.zeros((3, 5))
        preds[:, 3] = [0.01, 0.02, -0.01]
        restored = restore_return_predictions(preds, current_close=100.0, close_feat_idx=3)
        expected = 100.0 * np.exp(np.cumsum([0.01, 0.02, -0.01]))
        np.testing.assert_allclose(restored["close"], expected, rtol=1e-7)

    def test_stand_features_no_nan(self):
        df = _make_sample_klines(80)
        stand_features(df, 30)
        self.assertEqual(len(df), 50)
        self.assertFalse(df[["openScaled", "highScaled", "lowScaled", "closeScaled", "volumeLogScaled"]].isna().any().any())


class TestChannelModel(unittest.TestCase):
    def test_channel_specific_dlinear_roundtrip(self):
        df = build_return_features(_make_sample_klines(100), vol_window=30)
        data = df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        model = train_only(
            data=data,
            seq_len=20,
            pred_len=3,
            epochs=5,
            lr=1e-3,
            seed=38,
            log=False,
            model_type="channel_dlinear",
            use_nlinear=False,
            cross_channel=True,
        )
        self.assertIsInstance(model, ChannelSpecificDLinear)
        pred_before = predict(data[-20:], model)
        self.assertEqual(pred_before.shape, (3, 5))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "test_model.pt"
            save_model(model, str(ckpt), model_type="channel_dlinear", model_kwargs={"use_nlinear": False, "cross_channel": True})
            loaded = load_model(str(ckpt))
            pred_after = predict(data[-20:], loaded)
            np.testing.assert_allclose(pred_before, pred_after, rtol=1e-6, atol=1e-6)

    def test_ridge_linear_deterministic_and_roundtrip(self):
        df = build_return_features(_make_sample_klines(120), vol_window=30)
        data = df[RETURN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        m1 = train_only(
            data=data, seq_len=20, pred_len=3, seed=37, log=False,
            model_type="ridge_linear", alpha=10.0,
        )
        m2 = train_only(
            data=data, seq_len=20, pred_len=3, seed=99, log=False,
            model_type="ridge_linear", alpha=10.0,
        )
        self.assertIsInstance(m1, RidgeLinearModel)
        p1 = predict(data[-20:], m1)
        p2 = predict(data[-20:], m2)
        np.testing.assert_allclose(p1, p2, rtol=1e-7, atol=1e-7)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "ridge_model.pt"
            save_model(m1, str(ckpt), model_type="ridge_linear", model_kwargs={"alpha": 10.0})
            loaded = load_model(str(ckpt))
            np.testing.assert_allclose(p1, predict(data[-20:], loaded), rtol=1e-6, atol=1e-6)


class TestLiveTradingSafety(unittest.TestCase):
    def test_symmetric_order_qty_and_deadband(self):
        long_qty = symmetric_order_qty(Decimal("2000"), 70000.0, sign=1, step=Decimal("0.001"))
        short_qty = symmetric_order_qty(Decimal("2000"), 70000.0, sign=-1, step=Decimal("0.001"))
        self.assertEqual(long_qty, Decimal("0.028"))
        self.assertEqual(short_qty, Decimal("-0.028"))

        # 预测仅比当前高 0.1%，低于 0.4% 死区阈值，不应开仓
        restored = {"close": np.array([70050.0, 70070.0, 70060.0])}
        self.assertEqual(state3(restored, quant=0, close_price=70000.0, threshold=0.004), Decimal("0"))

    def test_closing_position_does_not_place_stop_order(self):
        algo_calls = []
        cancel_algo_calls = []
        cancel_open_calls = []
        limit_calls = []
        positions = [Decimal("0.0")]

        res = execute_trade_plan(
            symbol="BTCUSDT",
            quant=Decimal("0.05"),
            change_quant=Decimal("-0.05"),
            close_price=70000.0,
            cancel_open_fn=lambda s: cancel_open_calls.append(s),
            cancel_algo_fn=lambda s: cancel_algo_calls.append(s),
            limit_order_fn=lambda s, side, q, p: limit_calls.append((s, side, q, p)) or {"orderId": 1},
            algo_order_fn=lambda s, t, side, tp: algo_calls.append((s, t, side, tp)),
            get_pos_fn=lambda s: positions[0],
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res["action"], "CLOSED")
        self.assertFalse(res["stop_placed"])
        self.assertEqual(len(cancel_open_calls), 1)
        self.assertEqual(len(cancel_algo_calls), 1)
        self.assertEqual(len(limit_calls), 1)
        self.assertEqual(limit_calls[0][1], "SELL")
        self.assertEqual(len(algo_calls), 0)

    def test_opening_position_places_matching_stop_order(self):
        algo_calls = []
        base_cfg = load_strategy_config(DEFAULT_CONFIG_PATH)

        # 1. 仅开启固定止损，不开启固定止盈与移动止盈 -> 仅下 1 笔 STOP_MARKET
        cfg_sl_only = replace(base_cfg, use_take_profit=False, use_trailing_take_profit=False, stop_market_rate=0.10)
        res = execute_trade_plan(
            symbol="BTCUSDT",
            quant=Decimal("0"),
            change_quant=Decimal("0.05"),
            close_price=70000.0,
            cfg=cfg_sl_only,
            cancel_open_fn=lambda s: True,
            cancel_algo_fn=lambda s: True,
            limit_order_fn=lambda s, side, q, p: {"orderId": 2},
            algo_order_fn=lambda s, t, side, tp=None, **kw: algo_calls.append((s, t, side, tp, kw)),
            get_pos_fn=lambda s: Decimal("0.05"),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res["action"], "OPENED")
        self.assertTrue(res["stop_placed"])
        self.assertFalse(res["trailing_tp_placed"])
        self.assertEqual(len(algo_calls), 1)
        self.assertEqual(algo_calls[0][1], "STOP_MARKET")
        self.assertEqual(algo_calls[0][2], "SELL")
        self.assertEqual(algo_calls[0][3], 63000.0)

        # 2. 同时开启移动止盈（回调 4% <= Binance 5% 限制）-> 挂 STOP_MARKET + TRAILING_STOP_MARKET
        algo_calls_ttp = []
        cfg_ttp = replace(
            base_cfg,
            use_take_profit=False,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            stop_market_rate=0.10,
        )
        res_ttp = execute_trade_plan(
            symbol="BTCUSDT",
            quant=Decimal("0"),
            change_quant=Decimal("-0.04"),
            close_price=70000.0,
            cfg=cfg_ttp,
            cancel_open_fn=lambda s: True,
            cancel_algo_fn=lambda s: True,
            limit_order_fn=lambda s, side, q, p: {"orderId": 3},
            algo_order_fn=lambda s, t, side, tp=None, **kw: algo_calls_ttp.append((s, t, side, tp, kw)),
            get_pos_fn=lambda s: Decimal("-0.04"),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res_ttp["action"], "OPENED")
        self.assertTrue(res_ttp["trailing_tp_placed"])
        self.assertEqual(len(algo_calls_ttp), 2)
        self.assertEqual(algo_calls_ttp[0][1], "STOP_MARKET")
        self.assertEqual(algo_calls_ttp[0][2], "BUY")
        self.assertEqual(algo_calls_ttp[0][3], 77000.0)
        self.assertEqual(algo_calls_ttp[1][1], "TRAILING_STOP_MARKET")
        self.assertEqual(algo_calls_ttp[1][2], "BUY")
        self.assertEqual(algo_calls_ttp[1][4]["activate_price"], 63000.0)
        self.assertEqual(algo_calls_ttp[1][4]["callback_rate"], 4.0)
        self.assertEqual(algo_calls_ttp[1][4]["reduce_only"], "true")

    def test_unfilled_order_cancels_cleanly_without_stop(self):
        algo_calls = []
        cancel_open_calls = []
        res = execute_trade_plan(
            symbol="BTCUSDT",
            quant=Decimal("0"),
            change_quant=Decimal("0.05"),
            close_price=70000.0,
            cancel_open_fn=lambda s: cancel_open_calls.append(s),
            cancel_algo_fn=lambda s: True,
            limit_order_fn=lambda s, side, q, p: {"orderId": 3},
            algo_order_fn=lambda s, t, side, tp: algo_calls.append((s, t, side, tp)),
            get_pos_fn=lambda s: Decimal("0"),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res["action"], "UNFILLED_CANCELLED")
        self.assertFalse(res["stop_placed"])
        self.assertEqual(len(cancel_open_calls), 2)  # 下单前撤单 + 超时撤单
        self.assertEqual(len(algo_calls), 0)


@unittest.skipIf(BacktestConfig is None, "独立 backtest_walkforward 模块已不在当前项目中")
class TestWalkForwardBacktest(unittest.TestCase):
    def test_backtest_smoke(self):
        df = _make_sample_klines(150)
        cfg = BacktestConfig(
            mode="return_dlinear",
            limit=90,
            seq_len=20,
            pred_len=3,
            vol_window=20,
            init_epochs=5,
            per_epochs=3,
            retrain_every=5,
            start_bar=110,
            seed=38,
        )
        res = run_single_backtest(df, cfg)
        self.assertEqual(res["bars"], 40)
        self.assertIn("sharpe", res)
        self.assertIn("max_dd", res)


class TestExampleLiveStrategyParity(unittest.TestCase):
    def test_predict_from_window_matches_live_runner(self):
        df = _make_sample_klines(120)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = replace(live_runner.CFG, strategy_mode="return_ridge")
            live_restored, live_close = live_runner._train_and_predict(
                df.copy(), cfg=cfg, model_path=Path(tmpdir) / "live_model.pt"
            )
            sim_restored, sim_close, _ = predict_from_window(df.copy(), strategy_mode="return_ridge")

        self.assertEqual(live_close, sim_close)
        np.testing.assert_allclose(live_restored["close"], sim_restored["close"], rtol=1e-10, atol=1e-10)

    def test_intrabar_stop_market_and_tp_toggle(self):
        # 多头触发止损
        long_state = compute_initial_risk_state(
            entry_price=50000.0,
            signed_qty=0.04,
            stop_market_rate=0.10,
            take_profit_rate=0.16,
            use_take_profit=False,
            use_trailing_stop=False,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=False,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=1,
        )
        ev = check_carried_risk_exit(long_state, bar_high=51000.0, bar_low=44900.0, use_take_profit=False)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.exit_price, 45000.0)
        self.assertEqual(ev.reason, "STOP_MARKET")

        # USE_TAKE_PROFIT=False 时不触发固定止盈
        ev_no_tp = check_carried_risk_exit(long_state, bar_high=59000.0, bar_low=49000.0, use_take_profit=False)
        self.assertIsNone(ev_no_tp)

    def test_example_simbtc_offline_csv_smoke(self):
        df = _make_sample_klines(130)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            df.to_csv(csv_path, index=False)
            out_fixed = simBTC(
                source="csv",
                csv_path=csv_path,
                limit=90,
                signal_threshold=0.002,
                notional_usdt=Decimal("2000"),
                use_kelly=False,
                save_csv=False,
            )
            out_kelly = simBTC(
                source="csv",
                csv_path=csv_path,
                limit=90,
                signal_threshold=0.002,
                notional_usdt=Decimal("2000"),
                use_kelly=True,
                save_csv=False,
            )
        self.assertEqual(out_fixed["metrics"]["bars"], 41)
        self.assertEqual(len(out_fixed["money_df"]), 41)
        self.assertEqual(out_fixed["money_df"]["date"].nunique(), 41)
        self.assertEqual(out_kelly["metrics"]["bars"], 41)
        self.assertIn("kelly_fraction", out_kelly["control_df"].columns)
        self.assertIn("notional", out_kelly["control_df"].columns)


class TestKellySizing(unittest.TestCase):
    def test_kelly_classic_and_trading_formulas(self):
        # 60% 胜率，平均盈利 +6%，平均亏损 -4% -> b = 1.5
        rets = [0.06] * 6 + [-0.04] * 4
        est_classic = compute_kelly_fraction(
            rets,
            mode="classic",
            kelly_fraction=1.0,
            min_trades=5,
            min_fraction=0.0,
            max_fraction=2.0,
        )
        # classic: 0.6 - 0.4 / 1.5 = 1/3
        self.assertAlmostEqual(est_classic.raw_kelly, 1.0 / 3.0, places=6)
        self.assertAlmostEqual(est_classic.fraction, 1.0 / 3.0, places=6)

        est_trading = compute_kelly_fraction(
            rets,
            mode="trading",
            kelly_fraction=0.5,
            min_trades=5,
            min_fraction=0.1,
            max_fraction=10.0,
        )
        # trading: 0.6 / 0.04 - 0.4 / 0.06 = 15 - 6.6666667 = 8.3333333; half = 4.1666667
        self.assertAlmostEqual(est_trading.raw_kelly, 0.6 / 0.04 - 0.4 / 0.06, places=6)
        self.assertAlmostEqual(est_trading.fraction, 0.5 * (0.6 / 0.04 - 0.4 / 0.06), places=6)

    def test_kelly_warmup_lookback_and_clamping(self):
        # 样本不足 -> fallback
        warmup = compute_kelly_fraction([0.05, -0.02], min_trades=10, default_fraction=0.4)
        self.assertTrue(warmup.used_fallback)
        self.assertAlmostEqual(warmup.fraction, 0.4, places=6)

        # 全亏样本 -> 截断到 min_fraction
        all_loss = compute_kelly_fraction([-0.03] * 12, min_trades=10, min_fraction=0.15)
        self.assertFalse(all_loss.used_fallback)
        self.assertAlmostEqual(all_loss.fraction, 0.15, places=6)

        # lookback 只看最近 N 笔
        hist = [-0.05] * 20 + [0.08] * 10
        recent = compute_kelly_fraction(hist, lookback=10, min_trades=10, max_fraction=0.9)
        self.assertEqual(recent.sample_count, 10)
        self.assertAlmostEqual(recent.fraction, 0.9, places=6)

        notional, _ = kelly_order_notional(Decimal("2500"), hist, lookback=10, min_trades=10, max_fraction=0.8)
        self.assertEqual(notional, Decimal("2000.00"))

    def test_live_resolve_order_notional_with_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            hist_path = Path(tmpdir) / "kelly_trades.csv"
            for i in range(12):
                ret = 0.05 if i % 3 != 0 else -0.03
                append_kelly_trade(
                    hist_path,
                    {
                        "date": f"2026-01-{i+1:02d}",
                        "side": "LONG",
                        "qty": 0.02,
                        "entry_price": 50000.0,
                        "exit_price": 50000.0 * (1.0 + ret),
                        "gross_profit": 1000.0 * ret,
                        "profit": 1000.0 * ret,
                        "return_pct": ret,
                        "reason": "SIGNAL",
                    },
                )
            df = load_kelly_history(hist_path)
            self.assertEqual(len(df), 12)

            notional, est = live_runner.resolve_order_notional(
                use_kelly=True,
                kelly_mode="trading",
                kelly_fraction=0.5,
                kelly_min_trades=10,
                kelly_max_fraction=1.0,
                use_live_balance=False,
                base_capital=Decimal("2000"),
                history_path=hist_path,
            )
            self.assertFalse(est.used_fallback)
            expected_equity = 2000.0 + float(df["profit"].sum())
            self.assertAlmostEqual(float(notional), expected_equity * est.fraction, delta=0.02)

            fixed_notional, fixed_est = live_runner.resolve_order_notional(
                use_kelly=False,
                base_capital=Decimal("2000"),
                history_path=hist_path,
            )
            self.assertIsNone(fixed_est)
            self.assertEqual(fixed_notional, Decimal("2000"))


class TestStrategyConfigLoader(unittest.TestCase):
    def test_default_config_loads_and_matches_runner(self):
        cfg = load_strategy_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg.symbol, live_runner.SYMBOL)
        self.assertEqual(cfg.interval, live_runner.INTERVAL)
        self.assertEqual(cfg.strategy_mode, live_runner.STRATEGY_MODE)
        self.assertEqual(cfg.notional_usdt, live_runner.NOTIONAL_USDT)
        self.assertEqual(cfg.use_kelly, live_runner.USE_KELLY)
        self.assertIsNone(cfg.kelly_lookback)
        self.assertTrue(cfg.sim_csv_path.name == "klines_12h_all.csv")

    def test_custom_toml_override_and_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.toml"
            custom_path.write_text(
                '[market]\nsymbol = "ETHUSDT"\ninterval = "4h"\nlimit = 200\n'
                '[model]\nstrategy_mode = "return_ridge"\nseq_len = 20\nwindow_size = 20\npred_len = 3\n'
                '[trading]\nnotional_usdt = "5000"\n'
                '[kelly]\nuse_kelly = false\nkelly_lookback = 25\n'
                '[live]\nschedule_times = ["00:01", "12:01"]\n',
                encoding="utf-8",
            )
            cfg = load_strategy_config(custom_path)
            self.assertEqual(cfg.symbol, "ETHUSDT")
            self.assertEqual(cfg.interval, "4h")
            self.assertEqual(cfg.limit, 200)
            self.assertEqual(cfg.notional_usdt, Decimal("5000"))
            self.assertFalse(cfg.use_kelly)
            self.assertEqual(cfg.kelly_lookback, 25)
            self.assertEqual(cfg.schedule_times, ("00:01", "12:01"))

            bad_path = Path(tmpdir) / "bad.toml"
            bad_path.write_text('[market]\nlimit = 10\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strategy_config(bad_path)

            bad_trailing = Path(tmpdir) / "bad_trailing.toml"
            bad_trailing.write_text(
                '[trading]\nuse_trailing_take_profit = true\ntrailing_tp_callback_rate = 1.5\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_strategy_config(bad_trailing)


class TestTrailingStopAndTakeProfit(unittest.TestCase):
    def test_long_trailing_stop_and_trailing_take_profit_lifecycle(self):
        # 入场 100.0，初始 SL=10% (90.0)，TSL=12%，TTP(act=+10%, cb=4%)
        state = compute_initial_risk_state(
            entry_price=100.0,
            signed_qty=1.0,
            stop_market_rate=0.10,
            take_profit_rate=0.16,
            use_take_profit=False,
            use_trailing_stop=True,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=2,
        )
        self.assertEqual(state["stop_price"], 90.0)
        self.assertFalse(state["trailing_tp_active"])

        # Bar 1: 上涨至 108 (<110 未激活 TTP)，TSL = 108*(1-0.12)=95.04 > 90.0 -> 上移
        state, tightened1 = update_trailing_risk_state(
            state,
            bar_high=108.0,
            bar_low=99.0,
            use_trailing_stop=True,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=2,
        )
        self.assertTrue(tightened1)
        self.assertFalse(state["trailing_tp_active"])
        self.assertAlmostEqual(state["stop_price"], 95.04, places=2)

        # Bar 2: 回落至 high=102，止损只能上移不能下移（仍为 95.04）
        state, tightened2 = update_trailing_risk_state(
            state,
            bar_high=102.0,
            bar_low=97.0,
            use_trailing_stop=True,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=2,
        )
        self.assertFalse(tightened2)
        self.assertAlmostEqual(state["stop_price"], 95.04, places=2)

        # Bar 3: 冲高至 120 (>= 110 激活 TTP)，回撤 4% -> 120*0.96 = 115.20
        state, tightened3 = update_trailing_risk_state(
            state,
            bar_high=120.0,
            bar_low=101.0,
            use_trailing_stop=True,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=2,
        )
        self.assertTrue(tightened3)
        self.assertTrue(state["trailing_tp_active"])
        self.assertAlmostEqual(state["stop_price"], 115.20, places=2)

        # 若收盘直接跌破 115.20 -> 收盘风控检测触发 TRAILING_TAKE_PROFIT
        breach = check_close_breaches_trailing_stop(state, current_close=114.5)
        self.assertIsNotNone(breach)
        self.assertEqual(breach.reason, "TRAILING_TAKE_PROFIT")

        # 若次日盘中跌破 115.20 -> 盘中触发 TRAILING_TAKE_PROFIT，止盈价 115.20
        intrabar = check_carried_risk_exit(state, bar_high=118.0, bar_low=114.8, use_take_profit=False)
        self.assertIsNotNone(intrabar)
        self.assertEqual(intrabar.exit_price, 115.20)
        self.assertEqual(intrabar.reason, "TRAILING_TAKE_PROFIT")

    def test_short_trailing_stop_tightens_downward_monotonically(self):
        state = compute_initial_risk_state(
            entry_price=100.0,
            signed_qty=-1.0,
            stop_market_rate=0.10,
            take_profit_rate=0.16,
            use_take_profit=False,
            use_trailing_stop=True,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=2,
        )
        self.assertEqual(state["stop_price"], 110.0)

        # 空头跌至 80（浮盈 +20% >= 10% 激活 TTP），回撤 4% -> 80*1.04 = 83.20
        state, tightened = advance_trailing_risk_over_bars(
            state,
            bars=[(98.0, 91.0), (92.0, 80.0)],
            use_trailing_stop=True,
            trailing_stop_rate=0.12,
            use_trailing_take_profit=True,
            trailing_tp_activation_rate=0.10,
            trailing_tp_callback_rate=0.04,
            price_precision=2,
        )
        self.assertTrue(tightened)
        self.assertTrue(state["trailing_tp_active"])
        self.assertAlmostEqual(state["stop_price"], 83.20, places=2)

        ev = check_carried_risk_exit(state, bar_high=84.0, bar_low=81.0, use_take_profit=False)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.exit_price, 83.20)
        self.assertEqual(ev.reason, "TRAILING_TAKE_PROFIT")

    def test_live_sync_trailing_stop_and_breach_exit_behavior(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base_cfg = load_strategy_config(DEFAULT_CONFIG_PATH)
            test_cfg = replace(
                base_cfg,
                use_kelly=True,
                use_trailing_stop=True,
                trailing_stop_rate=0.12,
                use_trailing_take_profit=True,
                trailing_tp_activation_rate=0.10,
                trailing_tp_callback_rate=0.04,
                stop_market_rate=0.10,
                price_precision=1,
            )
            state = compute_initial_risk_state(
                entry_price=50000.0,
                signed_qty=0.04,
                stop_market_rate=test_cfg.stop_market_rate,
                take_profit_rate=test_cfg.take_profit_rate,
                use_take_profit=test_cfg.use_take_profit,
                use_trailing_stop=test_cfg.use_trailing_stop,
                trailing_stop_rate=test_cfg.trailing_stop_rate,
                use_trailing_take_profit=test_cfg.use_trailing_take_profit,
                trailing_tp_activation_rate=test_cfg.trailing_tp_activation_rate,
                trailing_tp_callback_rate=test_cfg.trailing_tp_callback_rate,
                price_precision=test_cfg.price_precision,
            )
            state, tightened = update_trailing_risk_state(
                state,
                bar_high=56000.0,
                bar_low=50000.0,
                use_trailing_stop=test_cfg.use_trailing_stop,
                trailing_stop_rate=test_cfg.trailing_stop_rate,
                use_trailing_take_profit=test_cfg.use_trailing_take_profit,
                trailing_tp_activation_rate=test_cfg.trailing_tp_activation_rate,
                trailing_tp_callback_rate=test_cfg.trailing_tp_callback_rate,
                price_precision=test_cfg.price_precision,
            )
            self.assertTrue(tightened)
            self.assertAlmostEqual(state["stop_price"], 53760.0, places=1)

            cancelled = []
            placed = []
            sync_res = live_runner._sync_trailing_stop_on_exchange(
                "BTCUSDT",
                Decimal("0.04"),
                state,
                cfg=test_cfg,
                dry_run=False,
                cancel_algo_fn=lambda s: cancelled.append(s),
                algo_order_fn=lambda s, t, side, tp=None, **kw: placed.append((s, t, side, tp)),
            )
            self.assertEqual(sync_res["action"], "TRAILING_UPDATED")
            self.assertEqual(cancelled, ["BTCUSDT"])
            self.assertEqual(placed, [("BTCUSDT", "STOP_MARKET", "SELL", 53760.0)])

            # 持久化 open_state 验证可正常读写
            state_file = Path(tmpdir) / "open_state.json"
            live_runner.save_open_position_state(state_file, state)
            loaded = load_open_position_state(state_file)
            self.assertAlmostEqual(loaded["stop_price"], 53760.0, places=1)


if __name__ == "__main__":
    unittest.main()
