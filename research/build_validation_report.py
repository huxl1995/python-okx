"""Render reports and charts from completed offline experiments; no trading calls."""
from pathlib import Path
import os

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/strategy_validation'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

m=pd.read_csv(OUT/'experiments.csv').set_index('name')
s=pd.read_csv(OUT/'segments.csv')
b=pd.read_csv(OUT/'paired_bootstrap.csv')
f=pd.read_csv(OUT/'followup/experiments.csv').set_index('name')

LABELS={
 'baseline':'基准：alpha=10 / 预测3根', 'vol_cap_40':'仅高波动降仓：40%',
 'vol_cap_60':'仅高波动降仓：60%', 'vol_cap_80':'仅高波动降仓：80%',
 'ridge_30':'统一正则 alpha=30', 'ridge_100':'统一正则 alpha=100',
 'ridge_300':'统一正则 alpha=300', 'group_p01_v10':'分组正则：价格0.1 / 量10',
 'group_p01_v100':'分组正则：价格0.1 / 量100', 'group_p1_v100':'分组正则：价格1 / 量100',
 'calibration_base':'基准模型因果幅度校准', 'calibration_ridge100':'alpha100因果幅度校准',
 'vol_normalized_1000':'波动率归一化输入/目标', 'entry_vol_threshold':'波动率自适应开仓阈值',
 'horizon_6':'预测6根，原退出规则', 'horizon_12':'预测12根，原退出规则',
 'expiry_3':'预测3根，持仓最多3根', 'expiry_6':'预测3根，持仓最多6根',
 'expiry_12':'预测3根，持仓最多12根', 'renew_3':'预测3根，每3根续期确认',
 'prior_alpha100_vol60':'上轮候选：alpha100+降仓60%',
 'rolling_alpha':'上一年选alpha，下一年执行',
 'calibration_entry_only':'仅开仓校准，退出保留原预测',
 'horizon6_scaled_threshold':'预测6根，阈值按sqrt(2)提高',
 'horizon12_scaled_threshold':'预测12根，阈值按2提高',
}


def table(names, source=m):
    lines=['| 方案 | 累计收益 | 年化 | 最大回撤 | 夏普 | 平仓笔数 |',
           '|---|---:|---:|---:|---:|---:|']
    for name in names:
        r=source.loc[name]
        lines.append(f'| {LABELS[name]} | {r.total_return:.2%} | {r.annual_return:.2%} | {r.max_drawdown:.2%} | {r.sharpe:.2f} | {r.trades:.0f} |')
    return '\n'.join(lines)


def annual_table(names):
    pivot=s[s.frequency=='Y'].pivot(index='name',columns='period',values='net_pnl')
    lines=['| 方案 | 2024净盈利 | 2025净盈利 | 2026净盈利（截至12-13） |',
           '|---|---:|---:|---:|']
    for name in names:
        r=pivot.loc[name]
        lines.append(f'| {LABELS[name]} | {r["2024"]:.2f} | {r["2025"]:.2f} | {r["2026"]:.2f} |')
    return '\n'.join(lines)


report='''# 五项策略与模型优化：离线验证报告

## 执行范围与验证边界

- 数据与基准：当前项目 BTCUSDT 12h 本地 CSV，2023-11-04 12:00 至 2026-12-13 00:00，共2270根评价K线；初始本金4000 USDT，固定名义金额、手续费和原风控口径不变。
- 第一阶段：结果产生前保存固定候选协议，21个静态场景 + 1个历史滚动选参场景。保留全部失败结果。
- 第二阶段：观察第一轮后，针对校准和预测期两个混杂因素追加3个机制检查，单独标记，不能冒充预先冻结测试。
- **当前历史已在上一轮研究中被观察，全部结果仍是探索性历史验证，不是未触碰的样本外测试。** 训练、校准、动态选参按时间因果执行，不能消除之前观察历史造成的选择偏差。
- 年/季度指标来自连续持仓净值，不在分段边界清仓或重置本金。季度胜出数量排除首尾不完整季度，共11个完整季度。
- 新增仅在 `research/`、`docs/strategy_validation/` 和离线测试中；没有改动实盘入口、共享策略或策略配置。

## 核心判断

1. **优先保留 alpha=30 作为下一阶段候选，而不是直接推 alpha=100。** 全期、完整年度、最差季度表现更均衡，但仍非盈利保证。
2. **高波动降仓60%只得到小幅改善。** 已逐根确认交易时点、方向、风控触发完全不变，只变数量；不能宣称解决了尾部回撤。
3. 分组正则化这组候选没有稳定改进；放松价格特征惩罚过多，反而明显变差。
4. 简单幅度校准显著减少交易，降低最大回撤的同时失去后期收益；自适应开仓阈值比该校准方案更值得研究。
5. 延长预测期和强制限制持仓是两件事。预测12根有候选价值；到期强制退出/定期续期在本组实验明显不理想。预测12根的优势对阈值尺度敏感，不能直接认定预测更准。

## 1. 保留原信号与止盈止损，仅高波动降仓

定义：最近30根已收盘12h对数收益的样本标准差乘sqrt(730)，得到年化波动率估计 sigma。

```
新开仓名义金额 = 4000 × min(1, 波动率阈值 / sigma)
```

不开杠杆，不在低波动时超过4000，不在已有持仓内再平衡；平仓总是平掉实际数量。阈值40%/60%/80%不是账户未来波动率承诺。

'''+table(['baseline','vol_cap_40','vol_cap_60','vol_cap_80'])+'''

在122次开仓中，60%方案有32次减仓。逐根 `change`、`stop_change`、`quant` 的符号与基准完全一致，确保没有偷偷改成信号过滤。

60%方案净利润只增加58.43 USDT，最大回撤仅减少约0.26个百分点；最差90天净值变化仍为-1544.08 USDT，与基准相同。它是小幅风险调节候选，不是强收益来源。

## 2. 更强 Ridge 正则与分期稳定性

'''+table(['baseline','ridge_30','ridge_100','ridge_300','rolling_alpha'])+'''

年度盯市净盈亏，单位USDT：

'''+annual_table(['baseline','ridge_30','ridge_100','vol_cap_60','rolling_alpha'])+'''

- alpha30在2024/2025/2026均超过基准，11个完整季度中6个超越基准、9个为正；最差季度-1142.88，对照-1543.26。
- alpha100全期收益更高，但2026盈利604.39，远低于基准1154.47；最长未恢复历史净值高点的时间约424.5天，对照238.5天。较小的最大回撤不等于更短的低迷期。
- alpha300恶化，说明“正则越强越好”不成立。
- alpha30的3根预测相关系数约0.0723，基准约0.0728，并没有同步明显提高；交易收益改善不能直接解释成预测能力显著增强。

### 真正按历史顺序选择 alpha 的附加验证

冻结规则：2023/2024使用原alpha10；2025起每年只看上一年10/30/100/300的历史结果，候选需上一年净利润>0、回撤<=20%、至少20笔平仓，再取夏普最高；不满足则回退alpha10。边界不强制清仓，采用当年所选模型产生后续信号。

该规则在2025/2026均选中alpha100，累计收益142.20%、回撤18.60%，没有胜过基准144.78%。这说明事后看全历史挑固定alpha100，不等于可实时执行的选参规则必然有效。

## 3. 价格与成交量分组正则化

实际实现的闭式目标：

```
min ||Y-XW-b||² + alpha_price * ||W_price||² + alpha_volume * ||W_volume||²
```

前4个通道为价格收益，第5个为成交量；所有滞后使用同组惩罚，截距不受惩罚；保留原输入尺度和目标。两组alpha相等时，测试验证退化为原Ridge。

'''+table(['baseline','group_p01_v10','group_p01_v100','group_p1_v100'])+'''

价格alpha=1、成交量alpha=100虽略增总收益，但回撤25.84%、2026亏损135.74，不属于稳定改进。价格惩罚放松到0.1时回撤超过43%。这只否定本轮具体配置，不代表所有分组正则都无效；不继续全样本扩网格寻找赢家。

## 4. 预测幅度校准与波动率尺度

### 幅度校准

使用原模型过去真实逐时滚动预测，而非当前模型在训练集上的拟合值。时点t只使用来源s满足s+3<=t的已兑现标签，最多730个来源、至少200个才开始校准。采用无截距乘数 beta，并以100个样本强度向beta=1收缩，裁剪到[0,1.5]，不允许反转预测方向。预热不足保留原预测。

校准形式为 `calibrated_return = beta * raw_return`；直接版同时影响开仓和反向退出。beta的2024/2025/2026平均值约0.759/0.372/0.229。

### 波动率尺度

- 输入/标签归一化：每根OHLC对数收益除以该根已可观察的滚动sigma；训练标签除以输入窗口末端sigma×sqrt(h)，预测时乘回当前尺度。**绝不使用标签期未来实现波动率。** 本次该模型使用alpha1000。
- 开仓阈值自适应：只在空仓时令阈值 `0.008 * clip(sigma_ann / 0.60, 0.5, 2)`；名义金额仍4000。已有仓位的反向退出阈值保持0.008。

'''+table(['baseline','calibration_base','calibration_ridge100','vol_normalized_1000','entry_vol_threshold'])+'''

校准后预测MSE约0.000893，低于原模型0.000917；但预测误差改善没有转化为更高交易收益。校准基准虽然回撤15.01%、夏普1.50，但2025净盈利只有72.73、2026亏损400.32；2026仅1笔平仓，全期有仓位时间由79.9%降到37.0%，最长未创新高约590天。这更像逐渐收缩交易活动，而非稳定增强预测能力。

自适应开仓阈值更有研究价值：累计收益173.21%，回撤18.33%，2025/2026分别盈利651.21/1654.74。但最差季度-1570.92略差于基准，且2024盈利略降，不能只报漂亮总收益。

## 5. 分清预测有效期与持仓退出规则

本轮把两个参数维度完全分开：

- **预测期h**：训练标签覆盖未来3/6/12根，即1.5/3/6天。标签样本数随h调整，不能包含尚未观察到的标签。
- **持仓规则**：原规则没有强制到期退出；另设最多持有3/6/12根的实验，以及每3根检查当前预测是否仍同方向且超过0.8%的续期实验。

价格止盈止损仍优先由原模拟器处理。强制到期只在收盘退出，本次不立即反手；下一次调度可重新入场。若原风控在盘中平仓并当根收盘重新入场，新仓的到期时钟重新开始。

'''+table(['baseline','horizon_6','horizon_12','expiry_3','expiry_6','expiry_12','renew_3'])+'''

预测12根保持原退出规则的2024/2025/2026净盈利为4374.40/635.41/2264.57 USDT；然而2026Q3仍亏1604.55，比原策略更差，而且有仓位时间提高到92.3%。全期最大回撤变小，有一部分可能来自之前积累了更多权益，并不意味着所有不利行情损失都变小。

到期强平和续期实验明显降低收益。本轮不建议把“预测未来36小时”直接改成“持仓36小时必须退出”。

## 6. 观察第一轮后追加的机制检查（单独披露）

为避免把阈值尺度变化误认为模型增强，追加：

1. 校准只控制开仓，持仓退出仍用原预测。
2. 6/12根预测期的共用信号阈值按sqrt(h/3)调整，分别约1.131%/1.6%；不改变价格止盈止损。该缩放仅是对照约定，不是已验证最优阈值。

'''+table(list(f.index),f)+'''

仅开仓校准未解决后期交易不足；预测12根的阈值从0.8%变为1.6%后，回撤升至35.73%。所以12根原阈值方案的改善与信号覆盖率/退出频率耦合，不能独立归因于更长预测期。这个方向继续研究应联合预先确定预测期和风险尺度阈值，而不是上线单个最高收益点。

## 7. 不确定性与统计边界

对每个候选与基准的逐根盯市盈亏差，采用相同日期的配对循环块重采样，块长30/60天、1000次，保存全部经验区间。这个近似保留部分时间相关性，但没有重新生成交易路径，也不包含模型选择和行情非平稳性的全部不确定性；**未做多重比较校正，不能据此宣称盈利显著或未来有保证。**

60天块的累计增量净盈利经验95%区间：

| 方案 | 实际增量USDT | 经验区间USDT |
|---|---:|---:|
'''
for name in ['vol_cap_60','ridge_30','ridge_100','horizon_12','entry_vol_threshold']:
    r=b[(b.name==name)&(b.block_bars==120)].iloc[0]
    report+=f'| {LABELS[name]} | {r.delta_net:.2f} | [{r.ci95_low:.2f}, {r.ci95_high:.2f}] |\n'
report+='''
## 8. 下一阶段可执行结论

- 保留原配置为基准，不自动部署本轮参数。
- 首要候选：**alpha30（其他规则保持原样）**；另行保持独立的**仅高波动降仓60%**候选，不把未测试的组合当作已验证。
- 研究候选：预测12根/原退出规则，以及自适应开仓阈值；二者均有尾部和尺度敏感性，需冻结规则后的新增数据。
- 暂不推进：本轮分组正则点、当前乘数校准、波动率归一化模型、强制持仓到期与续期规则。
- 新验证应在未参与本轮选择的数据或后续纸面交易上进行。仅重新切分本次已经观察的历史，不能恢复真正的独立留出集。

## 复现与文件

```bash
./venv/bin/python research/strategy_validation.py
# 只有数据、配置、研究脚本和特征代码校验一致时才复用预测：
./venv/bin/python research/strategy_validation.py --resume
./venv/bin/python research/strategy_followup.py
./venv/bin/python research/build_validation_report.py
./venv/bin/python -m unittest test.unit.test_strategy_validation -q
```

- `protocol.json`：第一阶段冻结候选、动态选参规则与源文件校验值。
- `experiments.csv` / `all_trials.md`：所有第一阶段结果，不只展示赢家。
- `segments.csv`：所有方案按年和季度指标。
- `yearly_pnl.csv` / `quarterly_pnl.csv`：分期净盈亏矩阵。
- `equity_*` / `trades_*` / `control_*` / `decision_*`：逐根权益、交易、仓位及决策审计。
- `calibration_*_audit.csv`：每根校准系数、样本数与最后可用标签来源。
- `rolling_selection.json`：每年实际采用的模型及允许的验证截止时间。
- `paired_bootstrap.csv`：所有配对块重采样经验区间。
- `prediction_quality.csv`：各模型按自身预测期评价的预测指标，不跨预测期直接比较原始MSE大小。
- `validation_checks.json`：基准对齐、降仓不改交易时点、生产代码未变的检查。
- `followup/`：3个第二阶段机制检查，含独立协议与完整输出。
- `tests.log`：回归测试结果；本轮新增15项合成数据测试，覆盖标签成熟时间、分组Ridge等价、校准限制、仓位/退出分离和时间顺序选择。

研究沿用原模拟器的成交成本假设，没有重新认证实盘可实现性，也没有增加工程整改或真实下单。
'''
(OUT/'README.md').write_text(report)
(OUT/'all_trials.md').write_text('# 全部第一阶段对照\n\n'+table(list(m.index))+'\n\n## 第二阶段机制检查\n\n'+table(list(f.index),f)+'\n')
for frequency,name in [('Y','yearly'),('Q','quarterly')]:
    s[s.frequency==frequency].pivot(index='period',columns='name',values='net_pnl').to_csv(OUT/f'{name}_pnl.csv')

fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for name,label in [('baseline','Baseline'),('ridge_30','Ridge alpha=30'),('horizon_12','12-bar forecast (exploratory)'),('vol_cap_60','60% vol sizing cap')]:
    d=pd.read_csv(OUT/f'equity_{name}.csv',parse_dates=['date'])
    eq=d.equity
    axes[0].plot(d.date,eq,label=label,lw=1.3)
    axes[1].plot(d.date,(eq/eq.cummax()-1)*100,lw=1.1)
axes[0].set_title('Historical research only — all data previously inspected')
axes[0].set_ylabel('Equity (USDT)'); axes[1].set_ylabel('Drawdown (%)'); axes[0].legend()
for ax in axes: ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=150); plt.close(fig)
q=s[s.frequency=='Q'].pivot(index='period',columns='name',values='net_pnl')
selected=q[['baseline','ridge_30','horizon_12','vol_cap_60','entry_vol_threshold']]
fig,ax=plt.subplots(figsize=(12,4.5))
selected.plot.bar(ax=ax,width=.85)
ax.axhline(0,color='black',lw=.8); ax.set_ylabel('Quarterly marked-to-market PnL (USDT)')
ax.set_title('Continuous positions; first and last quarters are partial')
ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(OUT/'quarterly.png',dpi=150);plt.close(fig)
print('Report and charts saved to',OUT)
