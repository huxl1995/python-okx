import logging
import os
from time import sleep
from typing import Optional
from datetime import datetime, timedelta, timezone
import time

import pandas as pd

from binance_sdk_derivatives_trading_usds_futures.derivatives_trading_usds_futures import (
    DerivativesTradingUsdsFutures,
    ConfigurationRestAPI,
    DERIVATIVES_TRADING_USDS_FUTURES_REST_API_PROD_URL,
)
from binance_sdk_derivatives_trading_usds_futures.rest_api.models import (
    KlineCandlestickDataIntervalEnum,
)

from binanace.config import get_binanace_restAPI

logging.basicConfig(level=logging.INFO)

KLINES_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
# Initialize DerivativesTradingUsdsFutures client
client = DerivativesTradingUsdsFutures(config_rest_api=get_binanace_restAPI())



def fetch_klines(
    symbol: str = "BTCUSDT",
    interval: str = KlineCandlestickDataIntervalEnum["INTERVAL_1m"].value,
    limit: int = 1000,
    start_time = None,
    end_time = None,
    only_closed: bool = False,
) -> pd.DataFrame:
    """
    从 Binance 获取 K 线数据并转换为标准 DataFrame。

    Args:
        only_closed: 为 True 时过滤掉尚未收盘（close_time > 当前时间）的最后一根 K 线，
                     确保实盘特征与回测完全对齐。

    Returns:
        包含 date, open, high, low, close, volume 列的 DataFrame
    """
    try:
        response = client.rest_api.kline_candlestick_data(
            symbol=symbol,
            interval=interval,
            limit=limit,
            start_time=start_time,
            end_time=end_time
        )

        rate_limits = response.rate_limits
        logging.info("fetch_klines() rate limits: %s", rate_limits)

        raw = response.data()
        logging.info("fetch_klines() fetched %s rows", len(raw))

        df = pd.DataFrame(raw, columns=KLINES_COLUMNS)
        df["date"] = pd.to_datetime(df["open_time"], unit="ms")
        df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if only_closed and len(df) > 0:
            now_ms = int(time.time() * 1000)
            df = df[df["close_time"] <= now_ms]

        return df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    except Exception as e:
        logging.error("fetch_klines() error: %s", e)
        raise


def klines(
    symbol: str = "BNBUSDT",
    interval: str = KlineCandlestickDataIntervalEnum["INTERVAL_1m"].value,
    limit: int = 1000,
) -> Optional[pd.DataFrame]:
    """兼容旧接口，返回标准化后的 K 线 DataFrame。"""
    return fetch_klines(symbol=symbol, interval=interval, limit=limit)


if __name__ == "__main__":
    end_time=datetime(2026,12,13,12,0,0)
    dataframe=pd.DataFrame()
    data = fetch_klines(interval="4h",end_time=int((end_time).timestamp()) * 1000,limit=1500)
    dataframe=pd.concat([dataframe,data],ignore_index=True)
    end_time = end_time - timedelta(hours=6000)
    data = fetch_klines(interval="4h",end_time=int((end_time).timestamp()) * 1000,limit=1500)
    dataframe=pd.concat([data,dataframe],ignore_index=True)
    end_time = end_time - timedelta(hours=6000)
    data = fetch_klines(interval="4h",end_time=int((end_time).timestamp()) * 1000,limit=1500)
    dataframe=pd.concat([data,dataframe],ignore_index=True)
    end_time = end_time - timedelta(hours=6000)
    data = fetch_klines(interval="4h",end_time=int((end_time).timestamp()) * 1000,limit=1500)
    dataframe=pd.concat([data,dataframe],ignore_index=True)
    end_time = end_time - timedelta(hours=6000)
    data = fetch_klines(interval="4h",end_time=int((end_time).timestamp()) * 1000,limit=1500)
    dataframe=pd.concat([data,dataframe],ignore_index=True)
    end_time = end_time - timedelta(hours=6000)
    data = fetch_klines(interval="4h",end_time=int((end_time).timestamp()) * 1000,limit=1500)
    dataframe=pd.concat([data,dataframe],ignore_index=True)
    dataframe.to_csv("klines_4h_all.csv")
    sleep(1)
    logging.info("klines sample:\n%s", dataframe.tail())
