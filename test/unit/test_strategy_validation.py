"""Synthetic-data tests for causal offline research; no files or exchange requests."""
from dataclasses import replace
from decimal import Decimal
import unittest

import numpy as np
import pandas as pd
import torch

from research.strategy_validation import (
    DecisionPolicy, ModelSpec, Scenario, causal_calibration, choose_alpha,
    design_matrix, rolling_alpha_forecast, solve_group_ridge,
)
from dline.config import load_strategy_config
from dline.data_stand import RETURN_FEATURE_COLUMNS, build_return_features
from dline.realtime_strategy import predict_from_window


def sample():
    rng=np.random.default_rng(46)
    close=100*np.exp(np.cumsum(rng.normal(0,.01,100)))
    return pd.DataFrame(dict(date=pd.date_range('2024-01-01',periods=100,freq='12h'),
        open=close,high=close*1.01,low=close*.99,close=close,volume=rng.uniform(100,1000,100)))


class TestResearchRidge(unittest.TestCase):
    def test_equal_group_penalties_reproduce_original_ridge(self):
        df=sample(); data=build_return_features(df,vol_window=6)[RETURN_FEATURE_COLUMNS].to_numpy()
        ret=solve_group_ridge(design_matrix(data,6,ModelSpec('test')),ModelSpec('test'))
        expected,close,_=predict_from_window(df,strategy_mode='return_ridge',seq_len=6,window_size=6,pred_len=3,ridge_alpha=10.)
        self.assertAlmostEqual(ret,expected['close'][-1]/close-1,places=7)

    def test_horizon_controls_label_coverage_and_sample_count(self):
        data=np.arange(100*5).reshape(100,5)/1000
        for horizon in (3,6,12):
            with self.subTest(horizon=horizon):
                x,y,_,_=design_matrix(data,6,ModelSpec('test',horizon=horizon))
                self.assertEqual(len(x),100-6-horizon+1)
                self.assertEqual(y.shape[1],horizon)
                self.assertAlmostEqual(y[-1,-1].item(),data[-1,3],places=7)

    def test_volatility_label_scale_uses_input_origin(self):
        data=np.full((30,5),.01); vol=np.full(30,.02)
        spec=ModelSpec('norm',vol_normalized=True)
        _,y,_,_=design_matrix(data,6,spec,vol)
        changed=vol.copy(); changed[6:]=.2
        _,y2,_,_=design_matrix(data,6,spec,changed)
        torch.testing.assert_close(y[0],y2[0])
        self.assertAlmostEqual(y[0,0].item(),.01/(.02*np.sqrt(3)),places=6)


class TestCausalCalibration(unittest.TestCase):
    def test_unmatured_labels_cannot_change_past_outputs(self):
        pred=np.linspace(.005,.02,80); actual=.4*pred
        args=dict(horizon=3,window=25,min_samples=5)
        calibrated,audit=causal_calibration(pred,actual,**args)
        changed=actual.copy(); changed[28:]=100
        altered,_=causal_calibration(pred,changed,**args)
        # At t=30 only labels originating at <=27 have matured.
        np.testing.assert_array_equal(calibrated[:31],altered[:31])
        self.assertTrue((audit.last_eligible_origin<=audit.row-3).iloc[3:].all())

    def test_warmup_falls_back_and_no_future_backfill(self):
        pred=np.full(40,.01); actual=np.full(40,-.02)
        output,audit=causal_calibration(pred,actual,horizon=3,min_samples=10,prior_samples=0)
        np.testing.assert_array_equal(output[:12],pred[:12])
        self.assertEqual(output[12],0)
        self.assertEqual(audit.iloc[12]['samples'],10)

    def test_calibration_never_inverts_signal_or_exceeds_bound(self):
        pred=np.linspace(.001,.01,50)
        for scale in (-100,100):
            out,audit=causal_calibration(pred,pred*scale,min_samples=3,prior_samples=0)
            self.assertTrue(audit.beta.between(0,1.5).all())
            self.assertTrue((out>=0).all())


class TestHoldingAndSizing(unittest.TestCase):
    def setUp(self):
        self.cfg=replace(load_strategy_config(),pred_len=3,signal_threshold=.008)
        self.kw=dict(threshold=.008,notional=Decimal('4000'),signal_mode='horizon',pred_len=3,qty_step=Decimal('.001'))

    def call(self,policy,idx,ret,q,vol=.8):
        date=pd.Timestamp('2024-01-01')+pd.Timedelta(hours=12*idx)
        return policy.decide(idx,date,ret,vol,q,100.,**self.kw)

    def test_size_cap_only_scales_entry_not_exit(self):
        p=DecisionPolicy(Scenario('vol','position',vol_cap=.4),self.cfg)
        self.assertEqual(self.call(p,0,.02,0),Decimal('20'))
        self.assertEqual(self.call(p,1,-.02,20),Decimal('-20'))
        self.assertEqual(self.call(p,2,.02,0,vol=.2),Decimal('40'))

    def test_hard_expiry_is_independent_of_forecast_direction(self):
        p=DecisionPolicy(Scenario('expiry','holding',max_holding_bars=3),self.cfg)
        self.assertEqual(self.call(p,0,.02,0),Decimal('40'))
        self.assertEqual(self.call(p,2,.02,40),0)
        self.assertEqual(self.call(p,3,.02,40),Decimal('-40'))
        self.assertEqual(len(p.forced_exits),1)

    def test_renewal_continues_only_with_supportive_prediction(self):
        p=DecisionPolicy(Scenario('renew','holding',renew_every=3),self.cfg)
        self.call(p,0,.02,0)
        self.assertEqual(self.call(p,3,.02,40),0)
        self.assertEqual(self.call(p,4,.001,40),0)
        self.assertEqual(self.call(p,6,.001,40),Decimal('-40'))

    def test_risk_exit_and_same_bar_reentry_reset_expiry_clock(self):
        p=DecisionPolicy(Scenario('expiry','holding',max_holding_bars=3),self.cfg)
        self.call(p,0,.02,0)
        self.call(p,2,.02,0)  # Prior position was closed by original risk logic.
        self.assertEqual(self.call(p,3,.02,40),0)
        self.assertEqual(self.call(p,5,.02,40),Decimal('-40'))

    def test_vol_threshold_does_not_change_existing_position_exit_rule(self):
        p=DecisionPolicy(Scenario('threshold','vol',entry_vol_threshold=True),self.cfg)
        self.assertEqual(self.call(p,0,.01,0,vol=1.2),0)
        self.assertEqual(self.call(p,1,-.01,40,vol=1.2),Decimal('-40'))


class TestChronologicalSelection(unittest.TestCase):
    def test_selector_uses_frozen_constraints(self):
        rows=pd.DataFrame([
            dict(name='baseline',net_pnl=20,max_drawdown=.1,closed_trades=30,sharpe=1),
            dict(name='ridge_100',net_pnl=200,max_drawdown=.19,closed_trades=25,sharpe=2),
            dict(name='ridge_300',net_pnl=500,max_drawdown=.3,closed_trades=30,sharpe=3)])
        self.assertEqual(choose_alpha(rows),'ridge_100')
        self.assertEqual(choose_alpha(rows.assign(net_pnl=-1)),'baseline')

    def test_later_year_results_cannot_change_earlier_selection(self):
        index=pd.to_datetime(['2024-12-31','2025-01-01','2026-01-01'])
        forecasts=pd.DataFrame(dict(baseline=[.01]*3,ridge_30=[.02]*3,ridge_100=[.03]*3,ridge_300=[.04]*3),index=index)
        rows=[]
        for year in (2024,2025,2026):
            for name,score in [('baseline',1),('ridge_30',2),('ridge_100',3),('ridge_300',4)]:
                rows.append(dict(frequency='Y',period=str(year),name=name,net_pnl=100,
                    max_drawdown=.1,closed_trades=30,sharpe=score))
        segments=pd.DataFrame(rows)
        a,_=rolling_alpha_forecast(forecasts,segments)
        segments.loc[segments.period=='2025','sharpe']=-100
        b,_=rolling_alpha_forecast(forecasts,segments)
        pd.testing.assert_series_equal(a.iloc[:2],b.iloc[:2])


class TestMechanismFollowups(unittest.TestCase):
    def test_entry_calibration_preserves_raw_exit_signal(self):
        from research.strategy_followup import EntryCalibrationPolicy
        cfg=replace(load_strategy_config(),signal_threshold=.008,pred_len=3)
        date=pd.Timestamp('2024-01-01')
        f=pd.DataFrame({'baseline':[-.02]},index=[date])
        policy=EntryCalibrationPolicy(Scenario('entry','followup','calibration_base'),cfg,f)
        args=dict(threshold=.008,notional=Decimal('4000'),signal_mode='horizon',pred_len=3,qty_step=Decimal('.001'))
        # Calibrated -0.2% blocks a new short, but raw -2% closes a held long.
        self.assertEqual(policy.decide(0,date,-.002,.6,0,100,**args),0)
        self.assertEqual(policy.decide(0,date,-.002,.6,Decimal('40'),100,**args),Decimal('-40'))

    def test_horizon_threshold_scales_both_entry_and_exit(self):
        cfg=replace(load_strategy_config(),signal_threshold=.016,pred_len=3)
        policy=DecisionPolicy(Scenario('h12','followup','horizon_12'),cfg)
        args=dict(threshold=.016,notional=Decimal('4000'),signal_mode='horizon',pred_len=3,qty_step=Decimal('.001'))
        date=pd.Timestamp('2024-01-01')
        self.assertEqual(policy.decide(0,date,-.01,.6,0,100,**args),0)
        self.assertEqual(policy.decide(0,date,-.01,.6,Decimal('40'),100,**args),0)
        self.assertEqual(policy.decide(0,date,-.02,.6,Decimal('40'),100,**args),Decimal('-40'))
