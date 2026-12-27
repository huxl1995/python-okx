"""Pure order-sizing helpers shared by live trading and offline backtests."""
from decimal import Decimal, ROUND_DOWN


def order_quantity(notional, price, sign, step) -> Decimal:
    """Floor absolute quantity to an actual lot-size multiple, not decimal places."""
    notional, price, step = (Decimal(str(value)) for value in (notional, price, step))
    if not all(value.is_finite() for value in (notional, price, step)):
        raise ValueError("notional, price and step must be finite")
    if notional < 0 or price <= 0 or step <= 0:
        raise ValueError("Require notional >= 0, price > 0 and step > 0")
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or 1")
    lots = (notional / price / step).to_integral_value(rounding=ROUND_DOWN)
    quantity = lots * step
    return quantity if sign > 0 else -quantity
