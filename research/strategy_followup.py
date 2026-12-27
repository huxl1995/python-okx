"""Post-first-round mechanism checks, not a new holdout or a pre-registered search.

1) Apply calibration only to entry, retaining original raw forecasts for exits.
2) Equalize the nominal signal hurdle across 3/6/12-bar forecast horizons using
   sqrt(h/3); this is a controlled scaling convention, not a volatility guarantee.
"""
from dataclasses import asdict, replace
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from research import strategy_validation as study
from dline.config import load_strategy_config

OUT=study.OUT/'followup'


class EntryCalibrationPolicy(study.DecisionPolicy):
    def __init__(self,scenario,cfg,forecasts):
        super().__init__(scenario,cfg)
        self.forecasts=forecasts

    def decide(self,idx,date,ret,annual_vol,quant,close,**kwargs):
        if quant != 0:
            ret=float(self.forecasts.loc[pd.Timestamp(date),'baseline'])
        return super().decide(idx,date,ret,annual_vol,quant,close,**kwargs)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=load_strategy_config(); df=study.load_market(cfg)
    f=pd.read_csv(study.OUT/'forecasts.csv',parse_dates=['date']).set_index('date')
    scenarios=[
        (study.Scenario('calibration_entry_only','mechanism_calibration','calibration_base'),cfg),
        (study.Scenario('horizon6_scaled_threshold','mechanism_horizon','horizon_6'),
         replace(cfg,signal_threshold=cfg.signal_threshold*np.sqrt(6/3))),
        (study.Scenario('horizon12_scaled_threshold','mechanism_horizon','horizon_12'),
         replace(cfg,signal_threshold=cfg.signal_threshold*np.sqrt(12/3))),
    ]
    study.json_write(OUT/'protocol.json',{
        'stage':'Mechanism follow-up after viewing first-round results; all failures reported.',
        'scenarios':[{'scenario':asdict(s),'signal_threshold':c.signal_threshold} for s,c in scenarios],
        'calibration_entry_only':'Calibrated signal only when flat; raw original horizon-3 signal for all held positions',
        'horizon_threshold':'Apply 0.008*sqrt(h/3) to BOTH entry and opposite-signal exit; price stops unchanged',
    })
    records=[]; segments=[]
    for scenario,config in scenarios:
        if scenario.name=='calibration_entry_only':
            with patch.object(study,'DecisionPolicy',side_effect=lambda s,c:EntryCalibrationPolicy(s,c,f)):
                m,seg,_,_,_=study.replay(df,f,config,scenario,OUT)
        else:
            m,seg,_,_,_=study.replay(df,f,config,scenario,OUT)
        records.append(m);segments.append(seg)
    pd.DataFrame(records).to_csv(OUT/'experiments.csv',index=False)
    pd.concat(segments,ignore_index=True).to_csv(OUT/'segments.csv',index=False)


if __name__=='__main__':
    main()
