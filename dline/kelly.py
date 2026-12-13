"""
凯利公式（Kelly Criterion）仓位管理模块。

支持两种计算模式：
1. trading（推荐用于现货/期货按名义价值下单）：
   k* = p / L - (1 - p) / W = (p * b - (1 - p)) / W
   其中 p 为胜率，W 为平均盈利单净收益率，L 为平均亏损单净亏损幅度，b = W / L。
   该形式显式考虑了交易单笔盈亏幅度（并非 100% 归零赌局），直接给出最佳名义仓位占总权益的比例。
2. classic（经典二元凯利公式）：
   f* = p - (1 - p) / b = (p * b - (1 - p)) / b
   保守地将经典二元凯利比例作为总权益投放比例。

均支持分数凯利缩放（如半凯利 kelly_fraction=0.5）、最小样本预热、滚动窗口及仓位上下限截断。
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

KELLY_HISTORY_COLUMNS = [
    "date",
    "side",
    "qty",
    "entry_price",
    "exit_price",
    "gross_profit",
    "profit",
    "return_pct",
    "reason",
]


@dataclass(frozen=True)
class KellyEstimate:
    fraction: float
    raw_kelly: float
    win_rate: float
    avg_win: float
    avg_loss: float
    payoff_ratio: float
    sample_count: int
    used_fallback: bool
    mode: str


def compute_kelly_fraction(
    trade_returns: Iterable[float],
    *,
    mode: str = "trading",
    kelly_fraction: float = 0.5,
    min_trades: int = 10,
    lookback: int | None = None,
    default_fraction: float = 0.5,
    min_fraction: float = 0.1,
    max_fraction: float = 1.0,
) -> KellyEstimate:
    """根据历史平仓单净收益率序列计算下一次开仓的名义资金比例。"""
    if mode not in ("trading", "classic"):
        raise ValueError(f"Unsupported kelly mode: {mode}")
    if kelly_fraction <= 0:
        raise ValueError("kelly_fraction must be positive")
    if min_fraction < 0 or max_fraction < min_fraction:
        raise ValueError("Require 0 <= min_fraction <= max_fraction")

    arr = np.asarray(list(trade_returns), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if lookback is not None and lookback > 0 and len(arr) > lookback:
        arr = arr[-lookback:]

    n = int(len(arr))
    if n < min_trades:
        fallback = float(np.clip(default_fraction, min_fraction, max_fraction))
        return KellyEstimate(
            fraction=fallback,
            raw_kelly=0.0,
            win_rate=0.0,
            avg_win=0.0,
            avg_loss=0.0,
            payoff_ratio=0.0,
            sample_count=n,
            used_fallback=True,
            mode=mode,
        )

    wins = arr[arr > 0.0]
    losses = arr[arr <= 0.0]
    win_rate = float(len(wins) / n)

    if len(wins) == 0:
        return KellyEstimate(
            fraction=float(min_fraction),
            raw_kelly=-1.0,
            win_rate=0.0,
            avg_win=0.0,
            avg_loss=float(np.mean(np.abs(losses))),
            payoff_ratio=0.0,
            sample_count=n,
            used_fallback=False,
            mode=mode,
        )

    avg_win = float(np.mean(wins))
    if len(losses) == 0:
        return KellyEstimate(
            fraction=float(max_fraction),
            raw_kelly=float(max_fraction / kelly_fraction),
            win_rate=1.0,
            avg_win=avg_win,
            avg_loss=0.0,
            payoff_ratio=float("inf"),
            sample_count=n,
            used_fallback=False,
            mode=mode,
        )

    avg_loss = float(np.mean(np.abs(losses)))
    if avg_loss <= 1e-12:
        return KellyEstimate(
            fraction=float(max_fraction),
            raw_kelly=float(max_fraction / kelly_fraction),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            payoff_ratio=float("inf"),
            sample_count=n,
            used_fallback=False,
            mode=mode,
        )

    payoff_ratio = avg_win / avg_loss
    if mode == "classic":
        raw_kelly = win_rate - (1.0 - win_rate) / payoff_ratio
    else:
        raw_kelly = (win_rate / avg_loss) - ((1.0 - win_rate) / avg_win)

    applied = float(np.clip(kelly_fraction * raw_kelly, min_fraction, max_fraction))
    return KellyEstimate(
        fraction=applied,
        raw_kelly=float(raw_kelly),
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        payoff_ratio=float(payoff_ratio),
        sample_count=n,
        used_fallback=False,
        mode=mode,
    )


def kelly_order_notional(
    equity: Decimal | float,
    trade_returns: Iterable[float],
    **kelly_kwargs,
) -> tuple[Decimal, KellyEstimate]:
    """根据当前总权益与历史平仓收益率序列计算本次下单名义金额（USDT）。"""
    equity_dec = max(Decimal(str(equity)), Decimal("0"))
    est = compute_kelly_fraction(trade_returns, **kelly_kwargs)
    notional = (equity_dec * Decimal(f"{est.fraction:.8f}")).quantize(
        Decimal("0.01"), rounding=ROUND_DOWN
    )
    return notional, est


def load_kelly_history(history_path: Path | str) -> pd.DataFrame:
    path = Path(history_path)
    if not path.exists():
        return pd.DataFrame(columns=KELLY_HISTORY_COLUMNS)
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=KELLY_HISTORY_COLUMNS)
    return df


def append_kelly_trade(history_path: Path | str, trade_record: dict) -> None:
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = load_kelly_history(path)
    new_row = pd.DataFrame([trade_record])
    out = pd.concat([df, new_row], ignore_index=True) if not df.empty else new_row
    out.to_csv(path, index=False)


def load_open_position_state(state_path: Path | str) -> dict | None:
    path = Path(state_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data else None
    except Exception:
        return None


def save_open_position_state(state_path: Path | str, state: dict | None) -> None:
    path = Path(state_path)
    if not state:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
