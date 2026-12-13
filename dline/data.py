import os

import pandas as pd
import numpy as np
from pandas.core.interchange.dataframe_protocol import DataFrame


def download(path):
    import baostock as bs

    # 登陆系统
    lg = bs.login()

    # 获取沪深A股历史K线数据
    # frequency="d"（日线），adjustflag="3"（后复权）
    rs = bs.query_history_k_data_plus("sh.600519",
        "date,code,open,high,low,close,volume,amount,turn",
        start_date="2020-01-01", end_date="2026-06-01",
        frequency="d", adjustflag="3")

    data_list = []
    while (rs.error_code == '0') & rs.next():
        data_list.append(rs.get_row_data())
    result = pd.DataFrame(data_list, columns=rs.fields)
    result.to_csv(path)
    print(result.head())

    # 登出系统
    bs.logout()
def convertData(oriPath,dstPath):
    data = np.loadtxt(oriPath, delimiter=",", skiprows=1,dtype=np.str_)
    print(data[3:7])
    np.savetxt(dstPath,data[:,3:7],delimiter=",",fmt="%s")
def pandaLoadData(path):
    return pd.read_csv(path)
def namedHistoryCandleSticks(data):
    data.columns=["index","ts","open","high","low","close","vol","volCcy","volCcyQuote","comfirm","null"]
    return data
def getEffectiveHistoryCandleSticks(data):
    data['date']=pd.to_datetime(data['ts'],unit='ms')
    return data[["date","open","high","low","close","volCcyQuote"]]
def removeOverRecord(data, colName, inplace=False):
    drop_index = []
    mean_col = colName + "Rolling_Mean"
    for i in range(len(data)):
        mean_val = data[mean_col].iloc[i]
        val = data[colName].iloc[i]
        if pd.notna(mean_val) and (val > 2 * mean_val or val < 0.5 * mean_val):
            drop_index.append(data.index[i])
    if inplace:
        data.drop(index=drop_index, inplace=True)
        data.reset_index(drop=True, inplace=True)
        return data
    return data.drop(index=drop_index).reset_index(drop=True)