"""Causal offline research for the five requested strategy/model questions.

No live runner imports, no exchange requests, no modifications to strategy.toml.
Outputs all frozen candidates and failures, rather than selecting a full-sample winner.
All supplied history has already been seen; historical walk-forward is NOT a new holdout.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import sys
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

OUT = ROOT / 'docs/strategy_validation'


@dataclass(frozen=True)
class ModelSpec:
    name: str
    price_alpha: float = 10.
    volume_alpha: float = 10.
    horizon: int = 3
    vol_normalized: bool = False


MODELS = [
    ModelSpec('baseline'), ModelSpec('ridge_30', 30., 30.),
    ModelSpec('ridge_100', 100., 100.), ModelSpec('ridge_300', 300., 300.),
    ModelSpec('group_p01_v10', .1, 10.),
    ModelSpec('group_p01_v100', .1, 100.), ModelSpec('group_p1_v100', 1., 100.),
    ModelSpec('vol_normalized_1000', 1000., 1000., vol_normalized=True),
    ModelSpec('horizon_6', horizon=6), ModelSpec('horizon_12', horizon=12),
]


@dataclass(frozen=True)
class Scenario:
    name: str
    family: str
    model: str = 'baseline'
    vol_cap: float | None = None
    entry_vol_threshold: bool = False
    max_holding_bars: int | None = None
    renew_every: int | None = None


SCENARIOS = [Scenario('baseline', 'baseline')]
SCENARIOS += [Scenario(f'vol_cap_{int(v*100)}', 'position', vol_cap=v) for v in (.4, .6, .8)]
SCENARIOS += [Scenario(m.name, 'regularization', model=m.name) for m in MODELS[1:4]]
SCENARIOS += [Scenario(m.name, 'group_regularization', model=m.name) for m in MODELS[4:7]]
SCENARIOS += [Scenario('calibration_base', 'calibration', model='calibration_base'),
              Scenario('calibration_ridge100', 'calibration', model='calibration_ridge100'),
              Scenario('vol_normalized_1000', 'vol_scale', model='vol_normalized_1000'),
              Scenario('entry_vol_threshold', 'vol_scale', entry_vol_threshold=True)]
SCENARIOS += [Scenario(m.name, 'forecast_horizon', model=m.name) for m in MODELS[-2:]]
SCENARIOS += [Scenario(f'expiry_{h}', 'holding_rule', max_holding_bars=h) for h in (3, 6, 12)]
SCENARIOS += [Scenario('renew_3', 'holding_rule', renew_every=3),
              Scenario('prior_alpha100_vol60', 'prior_candidate', model='ridge_100', vol_cap=.6)]


def json_write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def load_market(cfg):
    path = cfg.sim_csv_path.resolve()
    if ROOT not in path.parents:
        raise ValueError('Research only accepts data inside the current project')
    df = pd.read_csv(path, parse_dates=['date']).sort_values('date').drop_duplicates('date').reset_index(drop=True)
    if not df.date.diff().dropna().eq(pd.Timedelta(hours=12)).all():
        raise ValueError('This frozen protocol requires uninterrupted 12h data')
    if cfg.interval != '12h' or cfg.strategy_mode != 'return_ridge' or cfg.pred_len != 3:
        raise ValueError('Protocol is for return_ridge / 12h / horizon=3')
    return df


def design_matrix(data, seq_len, spec, bar_vol=None):
    """All training labels are entirely inside data (the observed history prefix)."""
    data = np.asarray(data, dtype=np.float32)
    total = seq_len + spec.horizon
    if len(data) < total:
        raise ValueError('Insufficient labeled history')
    windows = np.lib.stride_tricks.sliding_window_view(data, total, axis=0).transpose(0, 2, 1)
    x = windows[:, :seq_len].reshape(len(windows), -1).copy()
    y = windows[:, seq_len:, 3].copy()
    test = data[-seq_len:].reshape(1, -1).copy()
    restore_scale = 1.
    if spec.vol_normalized:
        if bar_vol is None or len(bar_vol) != len(data):
            raise ValueError('Causal volatility is required for normalized inputs/labels')
        vol = np.maximum(np.asarray(bar_vol, dtype=np.float64), 1e-4)
        normalized = data.copy()
        normalized[:, :4] /= vol[:, None]
        norm_windows = np.lib.stride_tricks.sliding_window_view(normalized, total, axis=0).transpose(0, 2, 1)
        x = norm_windows[:, :seq_len].reshape(len(windows), -1).copy()
        test = normalized[-seq_len:].reshape(1, -1).copy()
        # Label normalization uses volatility at the INPUT origin, not future realized vol.
        origin_scale = vol[seq_len-1:seq_len-1+len(windows)] * np.sqrt(spec.horizon)
        y = y / origin_scale[:, None]
        restore_scale = float(vol[-1] * np.sqrt(spec.horizon))
    x = torch.tensor(x, dtype=torch.float64)
    xb = torch.cat([x, torch.ones((len(x), 1), dtype=x.dtype)], 1)
    return xb, torch.tensor(y, dtype=torch.float64), torch.tensor(test, dtype=torch.float32), restore_scale


def solve_group_ridge(design, spec):
    xb, y, test, restore_scale = design
    penalties = torch.full((xb.shape[1],), spec.price_alpha, dtype=xb.dtype)
    penalties[4:-1:5] = spec.volume_alpha
    penalties[-1] = 0.  # Same unpenalized intercept as production Ridge.
    wb = torch.linalg.solve(xb.T @ xb + torch.diag(penalties), xb.T @ y)
    predicted = (test @ wb[:-1].float() + wb[-1].float()).numpy()[0] * restore_scale
    return float(np.expm1(np.clip(predicted, -.5, .5).sum()))


def causal_calibration(pred, realized, horizon=3, window=730, min_samples=200, prior_samples=100):
    """Scale-only calibration. At t only origins s with s+horizon <= t are usable.

    Beta has a prior towards 1 and is clipped to [0, 1.5]; no sign inversion.
    Unavailable labels and warmup periods never get backfilled from the future.
    """
    pred, realized = np.asarray(pred, float), np.asarray(realized, float)
    if len(pred) != len(realized):
        raise ValueError('Prediction and target arrays must align')
    calibrated = pred.copy(); audit = []
    for t in range(len(pred)):
        end = max(0, t-horizon+1)
        start = max(0, end-window)
        x, y = pred[start:end], realized[start:end]
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        beta = 1.
        if len(x) >= min_samples:
            sum_xx = float(x @ x)
            prior = prior_samples * sum_xx / len(x)
            if sum_xx > 1e-16:
                beta = float(np.clip((float(x @ y)+prior)/(sum_xx+prior), 0., 1.5))
        calibrated[t] = pred[t] * beta
        audit.append({'row':t, 'last_eligible_origin':end-1, 'samples':len(x), 'beta':beta})
    return calibrated, pd.DataFrame(audit)


def compute_forecasts(df, cfg, out, resume=False):
    identity = {
        'data_sha256':hashlib.sha256(cfg.sim_csv_path.read_bytes()).hexdigest(),
        'config':str(asdict(cfg)), 'models':[asdict(m) for m in MODELS],
        'research_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'feature_code_sha256':hashlib.sha256((ROOT/'dline/data_stand.py').read_bytes()).hexdigest(),
    }
    cache, metadata = out/'forecasts.csv', out/'forecast_cache.json'
    if resume and cache.exists() and metadata.exists() and json.loads(metadata.read_text()) == identity:
        return pd.read_csv(cache, parse_dates=['date']).set_index('date')
    features = build_return_features(df, vol_window=cfg.window_size)[RETURN_FEATURE_COLUMNS].to_numpy()
    sigma = np.log(df.close).diff().rolling(30).std().to_numpy()
    rows=[]; first=cfg.limit-1
    for idx in range(first,len(df)):
        left=idx-cfg.limit+1
        data=features[left:idx+1-cfg.window_size]
        vol=sigma[left+cfg.window_size:idx+1]
        row={'date':df.date.iloc[idx]}; designs={}
        for spec in MODELS:
            key=(spec.horizon,spec.vol_normalized)
            if key not in designs:
                designs[key]=design_matrix(data,cfg.seq_len,spec,vol)
            row[spec.name]=solve_group_ridge(designs[key],spec)
        if idx in (first,first+500,len(df)-1):
            original, close, _=predict_from_window(df.iloc[left:idx+1].copy(),seq_len=cfg.seq_len,
                window_size=cfg.window_size,pred_len=3,ridge_alpha=10.,seed=cfg.seed)
            np.testing.assert_allclose(row['baseline'],original['close'][-1]/close-1,atol=1e-7,rtol=1e-5)
        rows.append(row)
        if (idx-first)%400==0:
            print(f'Forecasts {idx-first+1}/{len(df)-first}',flush=True)
    f=pd.DataFrame(rows).set_index('date')
    market=df.set_index('date'); actual=market.close.shift(-3)/market.close-1
    for raw,name in [('baseline','calibration_base'),('ridge_100','calibration_ridge100')]:
        f[name],audit=causal_calibration(f[raw],actual.reindex(f.index))
        audit.insert(0,'date',f.index)
        audit.to_csv(out/f'{name}_audit.csv',index=False)
    f.to_csv(cache); json_write(metadata,identity)
    return f


class DecisionPolicy:
    """Local replay policy: price risk exits remain entirely inside original simBTC."""
    def __init__(self, scenario, cfg):
        self.scenario, self.cfg = scenario, cfg
        self.entry_index=None; self.next_renewal=None; self.last_quant=Decimal('0')
        self.audit=[]; self.forced_exits={}

    def decide(self, idx, date, ret, annual_vol, quant, close, **kwargs):
        q=Decimal(str(quant)); s=self.scenario
        if q==0:  # Includes a carried stop/take-profit fill earlier in this bar.
            self.entry_index=None; self.next_renewal=None
        threshold=float(kwargs['threshold'])
        multiplier=1.
        if s.vol_cap is not None and q==0:
            multiplier=min(1.,s.vol_cap/max(float(annual_vol),1e-8))
            kwargs['notional']*=Decimal(str(multiplier))
        if s.entry_vol_threshold and q==0:
            threshold*=float(np.clip(annual_vol/.60,.5,2.))
            kwargs['threshold']=threshold
        forced=None
        if q!=0 and self.entry_index is not None:
            age=idx-self.entry_index
            if s.max_holding_bars is not None and age>=s.max_holding_bars:
                forced='FORECAST_EXPIRY'
            elif s.renew_every is not None and idx>=self.next_renewal:
                if ret * (1 if q>0 else -1) <= self.cfg.signal_threshold:
                    forced='FORECAST_NOT_RENEWED'
                else:
                    self.next_renewal=idx+s.renew_every
        if forced:
            delta=-q; self.forced_exits[pd.Timestamp(date)]=forced
        else:
            restored={'close':np.full(self.cfg.pred_len,close*(1+ret))}
            delta=state3(restored,q,close,**kwargs)
        if q==0 and delta!=0:
            self.entry_index=idx
            self.next_renewal=idx+s.renew_every if s.renew_every else None
        self.audit.append(dict(date=date,predicted_return=ret,annual_vol=annual_vol,
                               threshold=threshold,notional_multiplier=multiplier,
                               quant_before=float(q),change=float(delta),forced_exit=forced))
        self.last_quant=q+delta
        return delta


def summary_segments(money, trades, capital, name):
    m=money.copy(); m['equity']=capital+m.clear_money.astype(float)
    m['pnl']=m.equity.diff().fillna(m.equity.iloc[0]-capital)
    records=[]
    for frequency in ('Y','Q'):
        for period,g in m.groupby(m.date.dt.to_period(frequency)):
            start_equity=float(g.equity.iloc[0]-g.pnl.iloc[0])
            path=np.r_[start_equity,g.equity.to_numpy()]
            rets=path[1:]/path[:-1]-1
            std=np.std(rets,ddof=1) if len(rets)>1 else 0.
            selected=trades[(trades.date>=g.date.iloc[0])&(trades.date<=g.date.iloc[-1])] if len(trades) else trades
            records.append(dict(name=name,frequency=frequency,period=str(period),start=str(g.date.iloc[0]),
                end=str(g.date.iloc[-1]),bars=len(g),net_pnl=float(g.pnl.sum()),
                period_return=float(path[-1]/path[0]-1),
                max_drawdown=float(-(path/np.maximum.accumulate(path)-1).min()),
                sharpe=float(np.sqrt(730)*np.mean(rets)/std) if std>0 else 0.,closed_trades=len(selected)))
    return m,pd.DataFrame(records)


def replay(df, forecasts, cfg, spec, out):
    market=df.set_index('date'); ann_vol=np.log(market.close).diff().rolling(30).std()*np.sqrt(730)
    index_lookup={date:i for i,date in enumerate(df.date)}
    policy=DecisionPolicy(spec,cfg); now={}
    def predict(window,**kwargs):
        date=pd.Timestamp(window.date.iloc[-1]); close=float(window.close.iloc[-1])
        now.update(date=date,close=close,ret=float(forecasts.loc[date,spec.model]))
        return {'close':np.full(cfg.pred_len,close*(1+now['ret']))},close,None
    def signal(restored,q,close,**kwargs):
        date=now['date']
        return policy.decide(index_lookup[date],date,now['ret'],float(ann_vol.loc[date]),q,close,**kwargs)
    params=dict(source='csv',csv_path=cfg.sim_csv_path,symbol=cfg.symbol,interval=cfg.interval,
        strategy_mode='return_ridge',limit=cfg.limit,seq_len=cfg.seq_len,window_size=cfg.window_size,
        pred_len=cfg.pred_len,ridge_alpha=cfg.ridge_alpha,signal_threshold=cfg.signal_threshold,
        notional_usdt=cfg.notional_usdt,qty_step=cfg.qty_step,use_kelly=False,
        stop_market_rate=cfg.stop_market_rate,take_profit_rate=cfg.take_profit_rate,
        use_take_profit=cfg.use_take_profit,use_trailing_stop=cfg.use_trailing_stop,
        trailing_stop_rate=cfg.trailing_stop_rate,use_trailing_take_profit=cfg.use_trailing_take_profit,
        trailing_tp_activation_rate=cfg.trailing_tp_activation_rate,
        trailing_tp_callback_rate=cfg.trailing_tp_callback_rate,price_precision=cfg.price_precision,
        trade_fee_rate=cfg.trade_fee_rate,seed=cfg.seed,save_csv=False,verbose=False)
    with patch.object(sim,'predict_from_window',side_effect=predict),patch.object(sim,'state3',side_effect=signal),contextlib.redirect_stdout(io.StringIO()):
        result=sim.simBTC(**params)
    money,trades,control=result['money_df'],result['trade_df'],result['control_df']
    if trades.empty:
        trades=pd.DataFrame(columns=['date','profit','reason'])
    trades=trades.copy(); trades['date']=pd.to_datetime(trades.date)
    for date,reason in policy.forced_exits.items():
        mask=(trades.date==date)&(trades.reason=='SIGNAL')
        assert mask.sum()==1, (date,reason)
        trades.loc[mask,'reason']=reason
    money,segments=summary_segments(money,trades,float(cfg.notional_usdt),spec.name)
    metric=dict(name=spec.name,family=spec.family,**result['metrics'])
    flags=money.equity < money.equity.cummax()-1e-9
    longest=run=0
    for under in flags:
        run=run+1 if under else 0; longest=max(longest,run)
    metric['max_underwater_days']=longest/2
    metric['worst_90day_pnl']=float(money.equity.diff(180).min())
    metric['expiry_exits']=len(policy.forced_exits)
    audit=pd.DataFrame(policy.audit)
    opens=audit[(audit.quant_before==0)&(audit.change!=0)]
    metric['entry_count']=len(opens)
    metric['average_entry_multiplier']=float(opens.notional_multiplier.mean()) if len(opens) else 0.
    metric['scaled_entries']=int((opens.notional_multiplier<1-1e-12).sum())
    money.to_csv(out/f'equity_{spec.name}.csv',index=False)
    trades.to_csv(out/f'trades_{spec.name}.csv',index=False)
    control.to_csv(out/f'control_{spec.name}.csv',index=False)
    audit.to_csv(out/f'decision_{spec.name}.csv',index=False)
    print(f'{spec.name}: return={metric["total_return"]:.2%} DD={metric["max_drawdown"]:.2%} Sharpe={metric["sharpe"]:.2f}',flush=True)
    return metric,segments,money,trades,control


def choose_alpha(previous_year_rows):
    """Frozen yearly selection objective, based ONLY on prior-year closed results."""
    candidates=previous_year_rows[
        previous_year_rows.name.isin(['baseline','ridge_30','ridge_100','ridge_300']) &
        (previous_year_rows.net_pnl>0) & (previous_year_rows.max_drawdown<=.20) &
        (previous_year_rows.closed_trades>=20)]
    if candidates.empty:
        return 'baseline'
    return str(candidates.sort_values(['sharpe','name'],ascending=[False,True]).iloc[0]['name'])


def rolling_alpha_forecast(forecasts, yearly):
    series=forecasts.baseline.copy(); audit=[]
    for year in sorted(forecasts.index.year.unique()):
        if year<2025:
            chosen='baseline'; reason='insufficient full validation year'
        else:
            previous=yearly[(yearly.frequency=='Y')&(yearly.period==str(year-1))]
            chosen=choose_alpha(previous); reason='prior-year-only selector'
        series.loc[series.index.year==year]=forecasts.loc[series.index.year==year,chosen]
        audit.append(dict(evaluation_year=int(year),chosen_model=chosen,
            latest_allowed_validation_date=f'{year-1}-12-31 23:59:59',reason=reason))
    return series,audit


def paired_bootstrap(money, baseline, block=120, draws=1000):
    """Circular blocks of paired marked-to-market PnL differences, not reordered trading.

    The percentile interval is exploratory (not adjusted for multiple comparisons).
    It relies on a resampling approximation and is not a future-profit bound.
    """
    delta=money.pnl.to_numpy()-baseline.pnl.to_numpy(); n=len(delta)
    rng=np.random.default_rng(20261227)
    starts=rng.integers(0,n,size=(draws,int(np.ceil(n/block))))
    idx=(starts[:,:,None]+np.arange(block))%n
    sampled=delta[idx.reshape(draws,-1)[:,:n]].sum(axis=1)
    low,high=np.quantile(sampled,[.025,.975])
    return dict(block_bars=block,delta_net=float(delta.sum()),ci95_low=float(low),ci95_high=float(high))


def prediction_diagnostics(df,forecasts):
    close=df.set_index('date').close; rows=[]
    horizons={m.name:m.horizon for m in MODELS}
    for name in forecasts:
        h=horizons.get(name,3)
        d=pd.DataFrame({'pred':forecasts[name], 'actual':(close.shift(-h)/close-1).reindex(forecasts.index)}).dropna()
        for period,g in [('all',d),*list(d.groupby(d.index.year))]:
            signal=g[g.pred.abs()>.008]
            rows.append(dict(model=name,period=str(period),horizon=h,n=len(g),
                mse=float(((g.pred-g.actual)**2).mean()),zero_mse=float((g.actual**2).mean()),
                corr=float(g.pred.corr(g.actual)),mean_prediction=float(g.pred.mean()),
                prediction_std=float(g.pred.std()),signal_count=len(signal),
                signal_accuracy=float((np.sign(signal.pred)==np.sign(signal.actual)).mean())))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true',help='Reuse forecasts only when data/config/code checksums match')
    args=parser.parse_args()
    torch.set_num_threads(1); cfg=load_strategy_config(); df=load_market(cfg)
    if cfg.ridge_alpha!=10. or cfg.use_kelly:
        raise ValueError('The frozen baseline assumes alpha=10 and fixed notional')
    OUT.mkdir(parents=True,exist_ok=True)
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [ROOT/'config/strategy.toml',ROOT/'dline/realtime_strategy.py',ROOT/'run/run_realtime_zscore.py',ROOT/'example/run_realtime_zscore.py']}
    # Written before any new result is computed. No post-hoc candidate additions.
    json_write(OUT/'protocol.json',{'config':asdict(cfg),'models':[asdict(m) for m in MODELS],
        'scenarios':[asdict(s) for s in SCENARIOS],
        'extra_scenario':'rolling_alpha: 2023/2024 baseline; yearly prior-year Sharpe selection among 10/30/100/300; pnl>0, DD<=20%, >=20 closed trades; otherwise baseline',
        'calibration':'rolling 730 eligible origins, minimum 200, beta prior 100 observations at 1, clipped [0,1.5]; s+h<=t',
        'volatility':'30 closed log returns, ddof=1, sqrt(730); entry sizing only, no leverage increase/no intratrade resizing',
        'limitations':'Already-inspected history. Fixed scenarios + causal historical selection; NOT an untouched holdout. Bootstrap not multiplicity-adjusted.',
        'protected_source_hashes':{str(k.relative_to(ROOT)):v for k,v in protected.items()}})
    forecasts=compute_forecasts(df,cfg,OUT,resume=args.resume)
    metrics=[]; segment_tables=[]; money_tables={}; baseline_control=None; checks=[]
    for spec in SCENARIOS:
        metric,segments,money,trades,control=replay(df,forecasts,cfg,spec,OUT)
        metrics.append(metric); segment_tables.append(segments); money_tables[spec.name]=money
        if spec.name=='baseline':
            baseline_control=control
            prior=ROOT/'docs/strategy_research/equity_baseline.csv'
            if prior.exists():
                original=pd.read_csv(prior,parse_dates=['date'])
                pd.testing.assert_series_equal(money.date,original.date,check_names=False)
                np.testing.assert_allclose(money.clear_money.astype(float),original.clear_money,rtol=0,atol=1e-8)
                prior_trades=pd.read_csv(ROOT/'docs/strategy_research/trades_baseline.csv',parse_dates=['date'])
                pd.testing.assert_frame_equal(trades,prior_trades,check_exact=False,rtol=1e-12,atol=1e-8)
                checks.append({'check':'baseline equity/trades identical to prior research','passed':True})
        if spec.family=='position':
            # Same openings, exits, risk triggers and signs; only quantities may differ.
            pd.testing.assert_series_equal(control.date,baseline_control.date)
            for col in ['change','stop_change','quant']:
                np.testing.assert_array_equal(np.sign(control[col]),np.sign(baseline_control[col]))
            checks.append({'check':f'{spec.name}: all trade/risk dates and directions unchanged','passed':True})
        pd.DataFrame(metrics).to_csv(OUT/'experiments.csv',index=False)
        pd.concat(segment_tables,ignore_index=True).to_csv(OUT/'segments.csv',index=False)
    segments=pd.concat(segment_tables,ignore_index=True)
    forecasts['rolling_alpha'],selection=rolling_alpha_forecast(forecasts,segments)
    json_write(OUT/'rolling_selection.json',selection)
    metric,seg,money,_,_=replay(df,forecasts,cfg,Scenario('rolling_alpha','historical_selection','rolling_alpha'),OUT)
    metrics.append(metric); segment_tables.append(seg); money_tables['rolling_alpha']=money
    segments=pd.concat(segment_tables,ignore_index=True)
    segments.to_csv(OUT/'segments.csv',index=False)
    metrics=pd.DataFrame(metrics)
    quarters=segments[segments.frequency=='Q']
    baseline_q=quarters[quarters.name=='baseline'].set_index('period').net_pnl
    for i,r in metrics.iterrows():
        q=quarters[quarters.name==r['name']].set_index('period').net_pnl
        # Partial first/last quarters are excluded from quarterly win rates.
        q=q.drop(index=[quarters.period.min(),quarters.period.max()],errors='ignore')
        metrics.loc[i,'full_quarters']=len(q)
        metrics.loc[i,'positive_quarters']=int((q>0).sum())
        metrics.loc[i,'quarters_beating_baseline']=int((q>baseline_q.reindex(q.index)+1e-8).sum())
        metrics.loc[i,'worst_quarter_pnl']=float(q.min())
    metrics.to_csv(OUT/'experiments.csv',index=False)
    bootstrap=[]
    for name,money in money_tables.items():
        if name!='baseline':
            for block in (60,120):
                bootstrap.append(dict(name=name,**paired_bootstrap(money,money_tables['baseline'],block)))
    pd.DataFrame(bootstrap).to_csv(OUT/'paired_bootstrap.csv',index=False)
    prediction_diagnostics(df,forecasts).to_csv(OUT/'prediction_quality.csv',index=False)
    for path,checksum in protected.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==checksum
    checks.append({'check':'strategy configuration and production entry points unmodified','passed':True})
    json_write(OUT/'validation_checks.json',checks)
    print('Completed',len(metrics),'frozen scenarios; outputs:',OUT,flush=True)


if __name__=='__main__':
    main()
