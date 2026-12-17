"""
统一持仓风控与移动止盈止损模块：
同时被实盘交易脚本 (run/run_realtime_zscore.py) 与历史回测脚本 (example/run_realtime_zscore.py) 调用，
保证初始止损/止盈、移动止损（Trailing Stop-Loss）与移动止盈（Trailing Take-Profit）的计算规则 100% 一致。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class RiskExitEvent:
    """盘中或收盘触发的风控平仓事件。"""

    exit_price: float
    reason: str


def _round_px(price: float, price_precision: int) -> float:
    return round(float(price), int(price_precision))


def compute_initial_risk_state(
    *,
    entry_price: float,
    signed_qty: float,
    stop_market_rate: float,
    take_profit_rate: float,
    use_take_profit: bool,
    use_trailing_stop: bool,
    trailing_stop_rate: float,
    use_trailing_take_profit: bool,
    trailing_tp_activation_rate: float,
    trailing_tp_callback_rate: float,
    price_precision: int,
    bar_date: str = "",
) -> dict:
    """开仓后初始化持仓风控状态（含初始固定止损、固定止盈、移动止损与移动止盈状态）。"""
    entry = _round_px(entry_price, price_precision)
    is_long = float(signed_qty) > 0

    if stop_market_rate > 0:
        raw_sl = entry * (1.0 - stop_market_rate) if is_long else entry * (1.0 + stop_market_rate)
        stop_price = _round_px(raw_sl, price_precision)
    else:
        stop_price = None

    if use_take_profit and take_profit_rate > 0:
        raw_tp = entry * (1.0 + take_profit_rate) if is_long else entry * (1.0 - take_profit_rate)
        take_profit_price = _round_px(raw_tp, price_precision)
    else:
        take_profit_price = None

    if use_trailing_take_profit and trailing_tp_activation_rate > 0:
        raw_act = (
            entry * (1.0 + trailing_tp_activation_rate)
            if is_long
            else entry * (1.0 - trailing_tp_activation_rate)
        )
        ttp_activate_price = _round_px(raw_act, price_precision)
    else:
        ttp_activate_price = None

    return {
        "date": str(bar_date),
        "signed_qty": float(signed_qty),
        "qty": abs(float(signed_qty)),
        "entry_price": entry,
        "initial_stop_price": stop_price,
        "stop_price": stop_price,
        "take_profit_price": take_profit_price,
        "best_price": entry,
        "trailing_stop_active": False,
        "trailing_tp_active": False,
        "trailing_tp_activate_price": ttp_activate_price,
        "use_trailing_stop": bool(use_trailing_stop),
        "trailing_stop_rate": float(trailing_stop_rate),
        "use_trailing_take_profit": bool(use_trailing_take_profit),
        "trailing_tp_activation_rate": float(trailing_tp_activation_rate),
        "trailing_tp_callback_rate": float(trailing_tp_callback_rate),
        "trailing_tp_algo_placed": False,
    }


def check_carried_risk_exit(
    state: dict | None,
    *,
    bar_high: float,
    bar_low: float,
    use_take_profit: bool,
) -> RiskExitEvent | None:
    """检查上一根 K 线结束时已生效的止损/移动止盈止损/固定止盈价格是否在当前 K 线盘中触发。"""
    if not state or float(state.get("signed_qty", 0.0)) == 0.0:
        return None

    is_long = float(state["signed_qty"]) > 0
    stop_price = state.get("stop_price")
    take_profit_price = state.get("take_profit_price")

    def _stop_reason() -> str:
        if state.get("trailing_tp_active"):
            return "TRAILING_TAKE_PROFIT"
        if state.get("trailing_stop_active"):
            return "TRAILING_STOP"
        return "STOP_MARKET"

    if is_long:
        if stop_price is not None and float(bar_low) <= float(stop_price):
            return RiskExitEvent(exit_price=float(stop_price), reason=_stop_reason())
        if use_take_profit and take_profit_price is not None and float(bar_high) >= float(take_profit_price):
            return RiskExitEvent(exit_price=float(take_profit_price), reason="TAKE_PROFIT_MARKET")
    else:
        if stop_price is not None and float(bar_high) >= float(stop_price):
            return RiskExitEvent(exit_price=float(stop_price), reason=_stop_reason())
        if use_take_profit and take_profit_price is not None and float(bar_low) <= float(take_profit_price):
            return RiskExitEvent(exit_price=float(take_profit_price), reason="TAKE_PROFIT_MARKET")

    return None


def update_trailing_risk_state(
    state: dict,
    *,
    bar_high: float,
    bar_low: float,
    use_trailing_stop: bool,
    trailing_stop_rate: float,
    use_trailing_take_profit: bool,
    trailing_tp_activation_rate: float,
    trailing_tp_callback_rate: float,
    price_precision: int,
) -> tuple[dict, bool]:
    """根据当前已收盘 K 线的最高/最低价单调更新持仓极值与移动止盈止损位。

    返回 `(updated_state, stop_tightened)`：
    - `best_price`: 多头单调递增（max），空头单调递减（min）。
    - `stop_price`: 多头只上移不下移（max），空头只下移不上移（min），保证绝不放大风险。
    - `trailing_tp_active`: 一旦浮盈达到 `trailing_tp_activation_rate` 即永久锁定为已激活状态。
    """
    updated = dict(state)
    signed_qty = float(updated.get("signed_qty", 0.0))
    if signed_qty == 0.0:
        return updated, False

    is_long = signed_qty > 0
    entry = float(updated["entry_price"])
    prev_stop = updated.get("stop_price")
    prev_stop_f = float(prev_stop) if prev_stop is not None else None

    best_price = float(updated.get("best_price") or entry)
    if is_long:
        best_price = max(best_price, float(bar_high))
    else:
        best_price = min(best_price, float(bar_low))
    updated["best_price"] = best_price

    candidate_stops: list[tuple[float, str]] = []

    # 1. 移动止损：始终以持仓极值为锚回撤 trailing_stop_rate，只向有利方向收紧
    if use_trailing_stop and trailing_stop_rate > 0:
        raw_tsl = best_price * (1.0 - trailing_stop_rate) if is_long else best_price * (1.0 + trailing_stop_rate)
        cand_tsl = _round_px(raw_tsl, price_precision)
        candidate_stops.append((cand_tsl, "TSL"))

    # 2. 移动止盈：盈利达到激活阈值后启动更紧的 callback_rate 回撤追踪
    ttp_active = bool(updated.get("trailing_tp_active", False))
    if use_trailing_take_profit and trailing_tp_activation_rate > 0 and trailing_tp_callback_rate > 0:
        if is_long and best_price >= entry * (1.0 + trailing_tp_activation_rate):
            ttp_active = True
        elif (not is_long) and best_price <= entry * (1.0 - trailing_tp_activation_rate):
            ttp_active = True

        if ttp_active:
            raw_ttp = (
                best_price * (1.0 - trailing_tp_callback_rate)
                if is_long
                else best_price * (1.0 + trailing_tp_callback_rate)
            )
            cand_ttp = _round_px(raw_ttp, price_precision)
            candidate_stops.append((cand_ttp, "TTP"))

    updated["trailing_tp_active"] = ttp_active

    new_stop = prev_stop_f
    for cand_px, kind in candidate_stops:
        if new_stop is None:
            improved = True
        elif is_long:
            improved = cand_px > new_stop
        else:
            improved = cand_px < new_stop

        if improved:
            new_stop = cand_px
            if kind == "TSL":
                updated["trailing_stop_active"] = True

    updated["stop_price"] = new_stop

    if prev_stop_f is None:
        stop_tightened = new_stop is not None
    elif new_stop is None:
        stop_tightened = False
    elif is_long:
        stop_tightened = new_stop > prev_stop_f
    else:
        stop_tightened = new_stop < prev_stop_f

    return updated, stop_tightened


def advance_trailing_risk_over_bars(
    state: dict,
    bars: Iterable[tuple[float, float]],
    *,
    use_trailing_stop: bool,
    trailing_stop_rate: float,
    use_trailing_take_profit: bool,
    trailing_tp_activation_rate: float,
    trailing_tp_callback_rate: float,
    price_precision: int,
) -> tuple[dict, bool]:
    """实盘连续多个周期未触发平仓时，按开仓后至今每根已收盘 K 线顺序重算最新止损/追踪位。"""
    curr = dict(state)
    any_tightened = False
    for bar_high, bar_low in bars:
        curr, tightened = update_trailing_risk_state(
            curr,
            bar_high=bar_high,
            bar_low=bar_low,
            use_trailing_stop=use_trailing_stop,
            trailing_stop_rate=trailing_stop_rate,
            use_trailing_take_profit=use_trailing_take_profit,
            trailing_tp_activation_rate=trailing_tp_activation_rate,
            trailing_tp_callback_rate=trailing_tp_callback_rate,
            price_precision=price_precision,
        )
        any_tightened = any_tightened or tightened
    return curr, any_tightened


def check_close_breaches_trailing_stop(
    state: dict | None,
    *,
    current_close: float,
) -> RiskExitEvent | None:
    """检查当前收盘价是否已经跌破/涨破刚刚收紧后的移动止损或移动止盈位（防止交易所报 -2021 立即触发错误）。"""
    if not state or float(state.get("signed_qty", 0.0)) == 0.0:
        return None
    stop_price = state.get("stop_price")
    if stop_price is None:
        return None

    is_long = float(state["signed_qty"]) > 0
    stop_f = float(stop_price)
    close_f = float(current_close)
    breached = (close_f <= stop_f) if is_long else (close_f >= stop_f)
    if not breached:
        return None

    if state.get("trailing_tp_active"):
        reason = "TRAILING_TAKE_PROFIT"
    elif state.get("trailing_stop_active"):
        reason = "TRAILING_STOP"
    else:
        reason = "STOP_MARKET"
    return RiskExitEvent(exit_price=close_f, reason=reason)
