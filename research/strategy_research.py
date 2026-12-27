"""Offline strategy diagnostics. Never imports live execution or writes strategy config.

Run: ./venv/bin/python research/strategy_research.py
Outputs: docs/strategy_research/ (all trials, not just the best).
The entire supplied history has already been inspected: these are exploratory
comparisons, NOT an untouched holdout or evidence of future profitability.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from example import run_realtime_zscore as sim
from dline.config import load_strategy_config
from dline.data_stand import RETURN_FEATURE_COLUMNS, build_return_features
from dline.realtime_strategy import predict_from_window, state3

OUT = ROOT / 'docs/strategy_research'
CFG = load_strategy_config()


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def dataset():
    d = pd.read_csv(CFG.sim_csv_path)
    d['date'] = pd.to_datetime(d.date)
    return d.sort_values('date').drop_duplicates('date').reset_index(drop=True)


def forecast_custom(data, *, alpha=10., standard=False, half_life=None, price_only=False):
    """Same labeled windows as StockDataset; fit preprocessing on training X only."""
    seq, pred = CFG.seq_len, CFG.pred_len
    data = np.asarray(data, dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(data, seq + pred, axis=0).transpose(0, 2, 1)
    x = torch.tensor(windows[:, :seq, :].reshape(len(windows), -1), dtype=torch.float64)
    y = torch.tensor(windows[:, seq:, 3], dtype=torch.float64)
    test = torch.tensor(data[-seq:].reshape(1, -1), dtype=torch.float64)
    if price_only:
        x[:, 4::5] = 0
        test[:, 4::5] = 0
    if standard:
        mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-8)
        x, test = (x - mean) / std, (test - mean) / std
    xb = torch.cat([x, torch.ones((len(x), 1), dtype=x.dtype)], dim=1)
    if half_life:
        weights = torch.exp2(-torch.arange(len(x)-1, -1, -1, dtype=x.dtype) / half_life)
        weights /= weights.mean()
    else:
        weights = torch.ones(len(x), dtype=x.dtype)
    reg = torch.eye(xb.shape[1], dtype=x.dtype) * alpha
    reg[-1, -1] = 0
    gram = xb.T @ (xb * weights[:, None]) + reg
    wb = torch.linalg.solve(gram, xb.T @ (y * weights[:, None]))
    # Original model stores float32 parameters and predicts in float32.
    predicted = (test.float() @ wb[:-1].float() + wb[-1].float()).numpy()[0]
    return np.expm1(np.clip(predicted, -.5, .5).sum())


def build_forecasts(df):
    start = CFG.limit - 1
    features = build_return_features(df, vol_window=CFG.window_size)[RETURN_FEATURE_COLUMNS].to_numpy()
    rows = []
    for idx in range(start, len(df)):
        window = df.iloc[idx-CFG.limit+1:idx+1].copy().reset_index(drop=True)
        restored, close, model = predict_from_window(
            window, strategy_mode='return_ridge', seq_len=CFG.seq_len,
            window_size=CFG.window_size, pred_len=CFG.pred_len,
            ridge_alpha=CFG.ridge_alpha, seed=CFG.seed)
        # Global causal features match features rebuilt within this window after warmup.
        data = features[idx-CFG.limit+1:idx+1-CFG.window_size]
        if idx in (start, start+500, len(df)-1):
            local = build_return_features(window, vol_window=CFG.window_size)[RETURN_FEATURE_COLUMNS].to_numpy()
            np.testing.assert_allclose(data, local, rtol=1e-9, atol=1e-9)
            expected = restored['close'][-1] / close - 1
            np.testing.assert_allclose(forecast_custom(data), expected, rtol=1e-5, atol=1e-7)
        weight = model.linear.weight.detach().numpy()[3::5].sum(axis=0).reshape(CFG.seq_len, 5)
        bias = float(model.linear.bias.detach().numpy()[3::5].sum())
        contributions = (data[-CFG.seq_len:].astype(np.float32) * weight).sum(axis=0)
        row = dict(date=df.date.iloc[idx], baseline=restored['close'][-1]/close-1,
                   intercept=bias, price_component=float(contributions[:4].sum()),
                   volume_component=float(contributions[4]))
        for name, kwargs in [('alpha_1', {'alpha':1.}), ('alpha_100', {'alpha':100.}),
                             ('standard_1000', {'standard':True, 'alpha':1000.}),
                             ('recent_180', {'half_life':180.}),
                             ('price_only', {'price_only':True})]:
            row[name] = forecast_custom(data, **kwargs)
        rows.append(row)
        if (idx-start) % 400 == 0:
            print(f'Forecasts {idx-start+1}/{len(df)-start}', flush=True)
    forecasts = pd.DataFrame(rows).set_index('date')
    forecasts.to_csv(OUT / 'forecasts.csv')
    write_json('feature_scales.json', {
        'std_all_history_diagnostic_only': dict(zip(RETURN_FEATURE_COLUMNS, features.std(axis=0))),
        'clip_15pct_counts': dict(zip(RETURN_FEATURE_COLUMNS[:4], (np.abs(features[:, :4]) >= .15).sum(0).tolist())),
        'decomposition_std': forecasts[['intercept','price_component','volume_component']].std().to_dict(),
    })
    return forecasts


def baseline_attribution():
    prefix = ROOT / 'example' / f'{CFG.limit}_{CFG.seed}_{CFG.interval}_{CFG.seq_len}_{CFG.pred_len}_return_ridge_fixed_{CFG.trade_fee_rate}_{CFG.sim_label}'
    trades = pd.read_csv(str(prefix)+'_trade_history.csv', parse_dates=['date'])
    control = pd.read_csv(str(prefix)+'_change_history.csv', parse_dates=['date'])
    money = pd.read_csv(str(prefix)+'_money.csv', parse_dates=['date'])
    equity = 4000 + money.clear_money
    dd = equity/equity.cummax()-1
    trough = dd.idxmin(); peak = equity.iloc[:trough+1].idxmax()
    groups = []
    for fields in [['side'], ['reason'], ['side','reason']]:
        for key, g in trades.groupby(fields):
            wins, losses = g[g.profit>0], g[g.profit<=0]
            groups.append(dict(group='/'.join(fields), key=str(key), trades=len(g),
                               net_pnl=g.profit.sum(), win_rate=(g.profit>0).mean(),
                               avg_win=wins.profit.mean(), avg_loss=losses.profit.mean(),
                               profit_factor=wins.profit.sum() / -losses.profit.sum() if len(losses) else None))
    pd.DataFrame(groups).to_csv(OUT/'trade_attribution.csv',index=False)
    # Recover entries using control flow; a risk exit may be followed by re-entry on the same bar.
    enriched=[]; entry_idx=None; t=0; previous_qty=0.
    for i, row in control.iterrows():
        risk_exit = row.stop_change != 0
        signal_exit = previous_qty != 0 and not risk_exit and row.change != 0
        if risk_exit or signal_exit:
            trade = trades.iloc[t].to_dict(); t+=1
            assert trade['date'] == row.date
            if entry_idx is not None:
                path = control.iloc[entry_idx+1:i+1]
                ep, side = trade['entry_price'], trade['side']
                trade['entry_date'] = control.date.iloc[entry_idx]
                trade['holding_bars'] = i-entry_idx
                trade['holding_days'] = (row.date-trade['entry_date']).total_seconds()/86400
                # Exit bar high/low may occur AFTER exit: these are bar-envelope bounds, not exact excursions.
                trade['mfe_bar_bound'] = ((path.high.max()/ep-1) if side=='LONG' else (1-path.low.min()/ep))
                trade['mae_bar_bound'] = ((1-path.low.min()/ep) if side=='LONG' else (path.high.max()/ep-1))
            enriched.append(trade); entry_idx=None
        if row.quant != 0 and (previous_qty == 0 or risk_exit):
            entry_idx=i
        previous_qty=row.quant
    assert t == len(trades)
    pd.DataFrame(enriched).to_csv(OUT/'trades_enriched.csv', index=False)
    write_json('baseline_attribution.json', {
        'max_dd_peak':str(money.date.iloc[peak]),'max_dd_trough':str(money.date.iloc[trough]),
        'peak_equity':equity.iloc[peak],'trough_equity':equity.iloc[trough],
        'max_dd':-dd.min(),'fees':money.money.iloc[-1]-money.clear_money.iloc[-1],
        'closed_profit':trades.profit.sum(),'mark_to_market_minus_closed_profit':money.clear_money.iloc[-1]-trades.profit.sum(),
        'best_5_profit':trades.nlargest(5,'profit').profit.sum(),
        'worst_5_profit':trades.nsmallest(5,'profit').profit.sum(),
        'holding_days':pd.DataFrame(enriched).holding_days.describe().to_dict(),
        'exposure_share':(control.quant!=0).mean(),
        'median_notional_over_equity':((control.quant*control.close).abs()/equity)[control.quant!=0].median(),
        'last_equity':equity.iloc[-1],
    })


def replay(df, forecasts, name, *, model='baseline', exit_threshold=None, vol_target=None,
           trend_filter=False, **overrides):
    current = {}
    market = df.set_index('date')
    close_ret = np.log(market.close).diff()
    volatility = close_ret.rolling(30).std()*np.sqrt(730)
    trend = market.close.ewm(span=120, adjust=False).mean()
    # Signal decisions only use the current closed bar and prior history.
    def cached_predict(window, **kwargs):
        date = pd.Timestamp(window.date.iloc[-1]); current['date']=date
        close = float(window.close.iloc[-1]); ret=float(forecasts.loc[date, model])
        return {'close':np.full(CFG.pred_len, close*(1+ret))}, close, None
    def signal(restored, quant, close, **kwargs):
        if exit_threshold is not None and quant != 0:
            kwargs['threshold'] = exit_threshold
        if vol_target is not None:
            vol = float(volatility.loc[current['date']])
            multiplier = min(1., vol_target / max(vol, 1e-8))
            kwargs['notional'] *= Decimal(str(multiplier))
        result = state3(restored, quant, close, **kwargs)
        if trend_filter and quant == 0 and result != 0:
            if (result > 0 and close < trend.loc[current['date']]) or (result < 0 and close > trend.loc[current['date']]):
                return Decimal('0')
        return result
    params = dict(source='csv', csv_path=CFG.sim_csv_path, symbol=CFG.symbol,
                  interval=CFG.interval, strategy_mode='return_ridge', limit=CFG.limit,
                  seq_len=CFG.seq_len, window_size=CFG.window_size, pred_len=CFG.pred_len,
                  ridge_alpha=CFG.ridge_alpha, signal_threshold=CFG.signal_threshold,
                  notional_usdt=CFG.notional_usdt, qty_step=CFG.qty_step,
                  use_kelly=False, stop_market_rate=CFG.stop_market_rate,
                  take_profit_rate=CFG.take_profit_rate, use_take_profit=CFG.use_take_profit,
                  use_trailing_stop=CFG.use_trailing_stop, trailing_stop_rate=CFG.trailing_stop_rate,
                  use_trailing_take_profit=CFG.use_trailing_take_profit,
                  trailing_tp_activation_rate=CFG.trailing_tp_activation_rate,
                  trailing_tp_callback_rate=CFG.trailing_tp_callback_rate,
                  price_precision=CFG.price_precision, trade_fee_rate=CFG.trade_fee_rate,
                  seed=CFG.seed, save_csv=False, verbose=False)
    params.update(overrides)
    with patch.object(sim,'predict_from_window',side_effect=cached_predict), patch.object(sim,'state3',side_effect=signal), contextlib.redirect_stdout(io.StringIO()):
        result=sim.simBTC(**params)
    money = result['money_df'].copy(); money.clear_money = money.clear_money.astype(float)
    money['equity']=float(CFG.notional_usdt)+money.clear_money
    metric=dict(name=name, **result['metrics'])
    for year,g in money.groupby(money.date.dt.year):
        before=money[money.date<g.date.iloc[0]]
        start_eq=float(before.equity.iloc[-1]) if len(before) else float(CFG.notional_usdt)
        metric[f'pnl_{year}']=float(g.equity.iloc[-1])-start_eq
        path=np.r_[start_eq,g.equity.to_numpy()]
        metric[f'dd_{year}']=float(-(path/np.maximum.accumulate(path)-1).min())
    result['money_df']=money
    money.to_csv(OUT/f'equity_{name}.csv',index=False)
    result['trade_df'].to_csv(OUT/f'trades_{name}.csv',index=False)
    print(f"{name}: net={metric['net_pnl']:.2f} dd={metric['max_drawdown']:.2%} sharpe={metric['sharpe']:.2f}",flush=True)
    return metric,result


def prediction_quality(df, f):
    m=df.set_index('date'); future=m.close.shift(-CFG.pred_len)/m.close-1
    data=pd.DataFrame({'pred':f.baseline, 'actual':future.reindex(f.index)}).dropna()
    rows=[]
    for year,g in [('all',data),*list(data.groupby(data.index.year))]:
        rows.append(dict(group=str(year), n=len(g), corr=g.pred.corr(g.actual),
                         mse=float(((g.pred-g.actual)**2).mean()),
                         zero_mse=float((g.actual**2).mean()),
                         signal_count=int((g.pred.abs()>.008).sum()),
                         signal_direction_accuracy=float((np.sign(g.loc[g.pred.abs()>.008,'pred'])==np.sign(g.loc[g.pred.abs()>.008,'actual'])).mean())))
    pd.DataFrame(rows).to_csv(OUT/'prediction_quality.csv',index=False)
    data['bucket']=pd.cut(data.pred,[-np.inf,-.012,-.008,-.004,0,.004,.008,.012,np.inf])
    data.groupby('bucket',observed=True).agg(n=('actual','size'),predicted=('pred','mean'),actual=('actual','mean')).to_csv(OUT/'prediction_buckets.csv')


def main():
    torch.set_num_threads(1); OUT.mkdir(exist_ok=True,parents=True)
    df=dataset(); baseline_attribution()
    write_json('manifest.json', {'config':asdict(CFG), 'csv_sha256':hashlib.sha256(CFG.sim_csv_path.read_bytes()).hexdigest(),
                               'protocol':'Exploratory fixed scenarios; full sample already inspected; yearly splits are diagnostic, not untouched holdout.',
                               'forecast_models':['baseline','alpha_1','alpha_100','standard_1000','recent_180','price_only']})
    forecasts=build_forecasts(df)
    prediction_quality(df,forecasts)
    scenarios=[('baseline',{}),('alpha_1',{'model':'alpha_1'}),('alpha_100',{'model':'alpha_100'}),
               ('standard_1000',{'model':'standard_1000'}),('recent_180',{'model':'recent_180'}),
               ('price_only',{'model':'price_only'}),
               ('threshold_006',{'signal_threshold':.006}),('threshold_010',{'signal_threshold':.010}),
               ('exit_000',{'exit_threshold':0.}),('exit_004',{'exit_threshold':.004}),
               ('stop_06',{'stop_market_rate':.06}),('stop_08',{'stop_market_rate':.08}),
               ('tp_activation_08',{'trailing_tp_activation_rate':.08}),
               ('tp_callback_03',{'trailing_tp_callback_rate':.03}),
               ('tp_callback_06',{'trailing_tp_callback_rate':.06}),
               ('no_trailing_tp',{'use_trailing_take_profit':False}),
               ('vol_cap_40',{'vol_target':.40}),('vol_cap_60',{'vol_target':.60}),
               ('trend_120',{'trend_filter':True})]
    results=[]
    write_json('scenarios.json',scenarios)
    for name,kw in scenarios:
        metric,result=replay(df,forecasts,name,**kw)
        if name=='baseline':
            assert abs(metric['net_pnl']-5791.233113)<1e-5, metric
            assert metric['trades']==121,metric
            assert metric['stop_count']==11 and metric['trailing_stop_count']==8 and metric['trailing_tp_count']==26
        results.append(metric)
        pd.DataFrame(results).to_csv(OUT/'experiments.csv',index=False)
    # Second-stage interactions are exploratory, chosen after the first-stage comparisons.
    # Log them separately so they cannot be mistaken for a pre-registered holdout test.
    interaction_scenarios = [
        ('alpha100_vol60', {'model':'alpha_100','vol_target':.60}),
        ('ensemble_10_100', {'model':'ensemble_10_100'}),
        ('ensemble_vol60', {'model':'ensemble_10_100','vol_target':.60}),
    ]
    forecasts['ensemble_10_100'] = (forecasts.baseline + forecasts.alpha_100) / 2
    write_json('interaction_scenarios_exploratory.json', interaction_scenarios)
    for name, kwargs in interaction_scenarios:
        metric, result = replay(df, forecasts, name, **kwargs)
        metric['stage'] = 'exploratory_interaction'
        results.append(metric)
    pd.DataFrame(results).to_csv(OUT/'experiments.csv',index=False)
    print('Saved all results to', OUT, flush=True)


if __name__=='__main__':
    main()
