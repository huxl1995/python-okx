import logging
from pathlib import Path

from binance_common.constants import DERIVATIVES_TRADING_USDS_FUTURES_REST_API_TESTNET_URL
from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
    ConfigurationRestAPI,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
)
from binance_sdk_derivatives_trading_usds_futures.rest_api.models import (
    NewOrderSideEnum,
)
from dotenv import load_dotenv

from binanace.config import get_binanace_restAPI
# Configure logging
logging.basicConfig(level=logging.INFO)


# Initialize DerivativesTradingUsdsFutures client
client = DerivativesTradingUsdsFutures(config_rest_api=get_binanace_restAPI())



def account_information_v3():
    try:
        response = client.rest_api.account_information_v3()

        rate_limits = response.rate_limits
        logging.info(f"account_information_v3() rate limits: {rate_limits}")

        data = response.data()
        logging.info(f"account_information_v3() response: {data}")
    except Exception as e:
        logging.error(f"account_information_v3() error: {e}")
def get_position_amt(symbol):
    response = client.rest_api.account_information_v3()
    data = response.data()
    for position in data.positions:
        if position.symbol==symbol:
            return float(position.position_amt)
    return 0


def get_margin_balance(asset: str = "USDT"):
    """返回合约账户保证金总权益（若查询失败返回 None）。"""
    try:
        response = client.rest_api.account_information_v3()
        data = response.data()
        if getattr(data, "total_margin_balance", None) is not None:
            return float(data.total_margin_balance)
        for item in getattr(data, "assets", None) or []:
            if getattr(item, "asset", None) == asset and getattr(item, "margin_balance", None) is not None:
                return float(item.margin_balance)
    except Exception as e:
        logging.error(f"get_margin_balance() error: {e}")
    return None


def get_position_info(symbol: str):
    """返回持仓；查询失败必须抛出异常，不能将未知状态当作空仓。"""
    try:
        response = client.rest_api.account_information_v3()
        data = response.data()
        positions = getattr(data, "positions", None)
        if positions is None:
            raise ValueError("Account response is missing positions")
        for position in positions:
            if position.symbol == symbol:
                return {
                    "position_amt": float(position.position_amt),
                    "entry_price": float(getattr(position, "entry_price", 0.0) or 0.0),
                }
    except Exception as e:
        logging.error(f"get_position_info() error: {e}")
        raise RuntimeError(f"Unable to determine position for {symbol}; trading must stop") from e
    return {"position_amt": 0.0, "entry_price": 0.0}
if __name__ == "__main__":
    print(get_position_amt('BTCUSDT'))