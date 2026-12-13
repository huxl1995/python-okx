import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dline.app import load_model, predict, save_model, train_only
from dline.data_stand import (
    RETURN_FEATURE_COLUMNS,
    build_return_features,
    restore_return_predictions,
    stand_features,
)
from dline.dlineModel import ChannelSpecificDLinear, RidgeLinearModel
from dline.stand import CSNStand, Type
from example.backtest_walkforward import BacktestConfig, run_single_backtest
from example.run_realtime_zscore import _check_intrabar_risk_order, predict_from_window, simBTC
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
        res = execute_trade_plan(
            symbol="BTCUSDT",
            quant=Decimal("0"),
            change_quant=Decimal("0.05"),
            close_price=70000.0,
            cancel_open_fn=lambda s: True,
            cancel_algo_fn=lambda s: True,
            limit_order_fn=lambda s, side, q, p: {"orderId": 2},
            algo_order_fn=lambda s, t, side, tp: algo_calls.append((s, t, side, tp)),
            get_pos_fn=lambda s: Decimal("0.05"),
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res["action"], "OPENED")
        self.assertTrue(res["stop_placed"])
        self.assertEqual(len(algo_calls), 1)
        self.assertEqual(algo_calls[0][1], "STOP_MARKET")
        self.assertEqual(algo_calls[0][2], "SELL")
        self.assertLess(algo_calls[0][3], 70000.0)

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
            orig_path = live_runner.MODEL_PATH
            orig_mode = live_runner.STRATEGY_MODE
            try:
                live_runner.MODEL_PATH = Path(tmpdir) / "live_model.pt"
                live_runner.STRATEGY_MODE = "return_ridge"
                live_restored, live_close = live_runner._train_and_predict(df.copy())
                sim_restored, sim_close, _ = predict_from_window(df.copy(), strategy_mode="return_ridge")
            finally:
                live_runner.MODEL_PATH = orig_path
                live_runner.STRATEGY_MODE = orig_mode

        self.assertEqual(live_close, sim_close)
        np.testing.assert_allclose(live_restored["close"], sim_restored["close"], rtol=1e-10, atol=1e-10)

    def test_intrabar_stop_market_and_tp_toggle(self):
        # 多头触发止损
        px, reason = _check_intrabar_risk_order(
            bar_high=51000.0,
            bar_low=44900.0,
            quant=Decimal("0.04"),
            stop_market_price=Decimal("45000.0"),
            take_profit_price=Decimal("58000.0"),
            use_take_profit=False,
        )
        self.assertEqual(px, Decimal("45000.0"))
        self.assertEqual(reason, "STOP_MARKET")

        # USE_TAKE_PROFIT=False 时不触发止盈
        px_no_tp, reason_no_tp = _check_intrabar_risk_order(
            bar_high=59000.0,
            bar_low=49000.0,
            quant=Decimal("0.04"),
            stop_market_price=Decimal("45000.0"),
            take_profit_price=Decimal("58000.0"),
            use_take_profit=False,
        )
        self.assertIsNone(px_no_tp)
        self.assertIsNone(reason_no_tp)

    def test_example_simbtc_offline_csv_smoke(self):
        df = _make_sample_klines(130)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample.csv"
            df.to_csv(csv_path, index=False)
            out = simBTC(
                source="csv",
                csv_path=csv_path,
                limit=90,
                signal_threshold=0.002,
                notional_usdt=Decimal("2000"),
                save_csv=False,
            )
        self.assertEqual(out["metrics"]["bars"], 41)
        self.assertEqual(len(out["money_df"]), 41)
        self.assertEqual(out["money_df"]["date"].nunique(), 41)


if __name__ == "__main__":
    unittest.main()
