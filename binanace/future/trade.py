from __future__ import annotations

import os
import logging
from pathlib import Path

from binance_common.constants import DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL
from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
    ConfigurationRestAPI,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
)
from binance_sdk_derivatives_trading_usds_futures.rest_api.models import (
    NewOrderSideEnum, NewAlgoOrderSideEnum,
)
from dotenv import load_dotenv

from binanace.config import get_binanace_restAPI
# Configure logging
logging.basicConfig(level=logging.INFO)


# Initialize DerivativesTradingUsdsFutures client
client = DerivativesTradingUsdsFutures(config_rest_api=get_binanace_restAPI())

def new_market_order(symbol,side,quant):
    try:
        response = client.rest_api.new_order(
            symbol=symbol,
            side=NewOrderSideEnum[side].value,
            type="MARKET",
            quantity=quant
        )

        rate_limits = response.rate_limits
        logging.info(f"new_order() rate limits: {rate_limits}")

        data = response.data()
        logging.info(f"new_order() response: {data}")
        return data
    except Exception as e:
        logging.error(f"new_order() error: {e}")
        return None
def new_limit_order(symbol,side,quant,price):
    try:
        response = client.rest_api.new_order(
            symbol=symbol,
            side=NewOrderSideEnum[side].value,
            type="LIMIT",
            quantity=quant,
            price=price,
            time_in_force="GTC"
        )

        rate_limits = response.rate_limits
        logging.info(f"new_order() rate limits: {rate_limits}")

        data = response.data()
        logging.info(f"new_order() response: {data}")
        return data
    except Exception as e:
        logging.error(f"new_order() error: {e}")
        return None
def cancel_all_open_orders(symbol):
    try:
        response = client.rest_api.cancel_all_open_orders(
            symbol=symbol,
        )

        rate_limits = response.rate_limits
        logging.info(f"cancel_all_open_orders() rate limits: {rate_limits}")

        data = response.data()
        logging.info(f"cancel_all_open_orders() response: {data}")
        return data
    except Exception as e:
        logging.error(f"cancel_all_open_orders() error: {e}")
        return None
def new_algo_order(
    symbol,
    type,
    side,
    trigger_price=None,
    *,
    quantity=None,
    reduce_only=None,
    close_position="true",
    activate_price=None,
    callback_rate=None,
    working_type="MARK_PRICE",
):
    try:
        kwargs = {
            "algo_type": "CONDITIONAL",
            "symbol": symbol,
            "side": NewAlgoOrderSideEnum[side].value,
            "type": type,
            "working_type": working_type,
        }
        if type == "TRAILING_STOP_MARKET":
            # 币安 TRAILING_STOP_MARKET 不允许与 closePosition 同时传入，需配合 quantity + reduce_only
            if quantity is not None:
                kwargs["quantity"] = float(quantity)
            if reduce_only is not None:
                kwargs["reduce_only"] = reduce_only
            if activate_price is not None:
                kwargs["activate_price"] = float(activate_price)
            if callback_rate is not None:
                kwargs["callback_rate"] = float(callback_rate)
        else:
            if close_position is not None:
                kwargs["close_position"] = close_position
            if trigger_price is not None:
                kwargs["trigger_price"] = float(trigger_price)
            kwargs["time_in_force"] = "GTC"

        response = client.rest_api.new_algo_order(**kwargs)

        rate_limits = response.rate_limits
        logging.info(f"new_algo_order() rate limits: {rate_limits}")

        data = response.data()
        logging.info(f"new_algo_order() response: {data}")
        return data
    except Exception as e:
        logging.error(f"new_algo_order() error: {e}")
        return None


def new_trailing_stop_order(
    symbol: str,
    side: str,
    quantity: float,
    callback_rate_pct: float,
    activate_price: float | None = None,
    working_type: str = "MARK_PRICE",
):
    """下达币安合约原生 TRAILING_STOP_MARKET 条件单（callback_rate_pct 范围 0.1~5.0）。"""
    return new_algo_order(
        symbol=symbol,
        type="TRAILING_STOP_MARKET",
        side=side,
        quantity=quantity,
        reduce_only="true",
        activate_price=activate_price,
        callback_rate=callback_rate_pct,
        working_type=working_type,
    )
def cancel_all_algo_open_orders(symbol):
    try:
        response = client.rest_api.cancel_all_algo_open_orders(
            symbol=symbol,
        )

        rate_limits = response.rate_limits
        logging.info(f"cancel_all_algo_open_orders() rate limits: {rate_limits}")

        data = response.data()
        logging.info(f"cancel_all_algo_open_orders() response: {data}")
        return data
    except Exception as e:
        logging.error(f"cancel_all_algo_open_orders() error: {e}")
        return None
def trailing_stop_market(symbol, stop_rate, callback_rate_pct=None):
    response = client.rest_api.position_information_v3(symbol)
    data = response.data()
    quant = 0.0
    entry_price = 0.0
    for position in data:
        if position.symbol == symbol:
            quant = float(position.position_amt)
            entry_price = float(position.entry_price)
    if quant == 0:
        return None
    side = "BUY" if quant < 0 else "SELL"
    if callback_rate_pct is not None and 0.1 <= float(callback_rate_pct) <= 5.0:
        activate_price = round(entry_price * (1 - stop_rate) if quant < 0 else entry_price * (1 + stop_rate), 2)
        return new_trailing_stop_order(
            symbol=symbol,
            side=side,
            quantity=abs(quant),
            callback_rate_pct=float(callback_rate_pct),
            activate_price=activate_price,
        )
    stop_price = (1 + stop_rate) * entry_price if quant < 0 else (1 - stop_rate) * entry_price
    return new_algo_order(symbol, "STOP_MARKET", side, round(stop_price, 2))
if __name__=="__main__":
    #new_order("BTCUSDT","BUY","MARKET",1)
    #new_market_order("BTCUSDT","SELL",0.01)
    #new_algo_order("BTCUSDT","SELL",81000)
    cancel_all_algo_open_orders('BTCUSDT')
    trailing_stop_market("BTCUSDT",0.001)
