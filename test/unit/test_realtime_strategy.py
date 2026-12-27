"""共享策略核心回归测试；使用合成 K 线和临时模型，不请求交易所。"""
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from dline import realtime_strategy as strategy
from dline.app import load_model, set_seed
from example import run_realtime_zscore as simulation
from run import run_realtime_zscore as live


def sample_klines():
    rng = np.random.default_rng(72)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .01, 64)))
    return pd.DataFrame({
        'date': pd.date_range('2025-01-01', periods=64, freq='12h'),
        'open': close, 'high': close * 1.01, 'low': close * .99,
        'close': close, 'volume': rng.uniform(100, 1000, 64),
    })


class TestSharedStrategy(unittest.TestCase):
    def test_entries_share_implementations(self):
        self.assertIs(live.state3, strategy.state3)
        self.assertIs(simulation.state3, strategy.state3)
        self.assertIs(simulation.predict_from_window, strategy.predict_from_window)
        self.assertIs(live.symmetric_order_qty, strategy.symmetric_order_qty)
        self.assertIs(live.CFG, simulation.CFG)

    def test_simulation_import_does_not_import_live_execution(self):
        code = (
            'import sys; import example.run_realtime_zscore; '
            'assert "run.run_realtime_zscore" not in sys.modules; '
            'assert "binanace.future.trade" not in sys.modules; '
            'assert "binanace.future.account" not in sys.modules'
        )
        subprocess.run([sys.executable, '-c', code], check=True,
                       cwd=Path(__file__).resolve().parents[2], capture_output=True)

    def test_signal_rules_unchanged(self):
        for mode in ('horizon', 'minmax'):
            for direction, prediction in ((1, 110), (-1, 90), (0, 100)):
                for position in (-2, 0, 2):
                    if direction == 0 or position * direction > 0:
                        expected = 0
                    elif position:
                        expected = -position  # 只平仓，不立即反手。
                    else:
                        expected = direction * 10
                    with self.subTest(mode=mode, direction=direction, position=position):
                        actual = strategy.state3(
                            {'close': [prediction] * 3}, position, 100,
                            threshold=.008, notional=Decimal('1000'),
                            signal_mode=mode, pred_len=3, qty_step=Decimal('.001'))
                        self.assertEqual(actual, Decimal(expected))

    def test_all_model_modes_match_live_adapter_and_preserve_inputs(self):
        for mode in ('return_ridge', 'return_dlinear', 'zscore'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                cfg = replace(strategy.CFG, strategy_mode=mode, seq_len=6, window_size=6,
                              pred_len=3, init_epochs=2, per_epochs=1)
                df = sample_klines()
                original = df.copy(deep=True)
                kwargs = dict(strategy_mode=mode, seq_len=6, window_size=6, pred_len=3,
                              init_epochs=2, per_epochs=1, ridge_alpha=cfg.ridge_alpha,
                              lr=cfg.lr, weight_decay=cfg.weight_decay, seed=cfg.seed)
                path = Path(tmp) / 'model.pt'
                sim_result, sim_close, model = simulation.predict_from_window(df, **kwargs)
                pd.testing.assert_frame_equal(df, original)
                live_input = df.copy()
                live_result, live_close = live._train_and_predict(live_input, cfg, path)
                self.assertEqual(sim_close, live_close)
                for key in sim_result:
                    np.testing.assert_array_equal(sim_result[key], live_result[key])
                if mode == 'zscore':
                    self.assertFalse(path.exists())
                    self.assertEqual(len(live_input), len(df) - cfg.window_size)
                else:
                    self.assertTrue(path.exists())
                    pd.testing.assert_frame_equal(live_input, original)
                    checkpoint = torch.load(path, weights_only=False)
                    self.assertEqual(checkpoint['model_type'],
                                     'ridge_linear' if mode == 'return_ridge' else 'channel_dlinear')
                if mode == 'return_dlinear':
                    # 加载模型会消耗初始化 RNG；模拟侧对齐该消耗后再比较续训。
                    set_seed(123)
                    load_model(str(path))
                    continued, _, _ = simulation.predict_from_window(df, model_state=model, **kwargs)
                    set_seed(123)
                    resumed, _ = live._train_and_predict(df.copy(), cfg, path)
                    for key in continued:
                        np.testing.assert_array_equal(continued[key], resumed[key])

    def test_checkpoint_failure_falls_back_to_initial_training(self):
        cfg = replace(strategy.CFG, strategy_mode='return_dlinear', seq_len=6,
                      window_size=6, pred_len=3, init_epochs=2, per_epochs=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'broken.pt'
            path.write_bytes(b'not a checkpoint')
            with patch.object(strategy, 'train_only', wraps=strategy.train_only) as train:
                live._train_and_predict(sample_klines(), cfg, path)
                self.assertIsNone(train.call_args.kwargs['model'])
                self.assertEqual(train.call_args.kwargs['epochs'], cfg.init_epochs)

    def test_checkpoint_hook_runs_before_prediction_only_for_return_models(self):
        for mode in ('return_ridge', 'return_dlinear', 'zscore'):
            with self.subTest(mode=mode):
                events = []
                original_predict = strategy.predict

                def checked_predict(*args, **kwargs):
                    events.append('predict')
                    return original_predict(*args, **kwargs)

                with patch.object(strategy, 'predict', side_effect=checked_predict):
                    strategy.predict_from_window(
                        sample_klines(), strategy_mode=mode, seq_len=6, window_size=6,
                        init_epochs=1, per_epochs=1,
                        on_model_trained=lambda model: events.append('save'))
                self.assertEqual(events, ['predict'] if mode == 'zscore' else ['save', 'predict'])
