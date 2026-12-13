import numpy as np
import pandas as pd

from dline.includedSelfZScoreRestorer import IncludedSelfZScoreRestorerFixed
from dline.realtimeRollingZScore import RealtimeRollingZScore
from dline.stand import CSNStand, Type


def apply_realtime_rolling_zscore(df, window_size, key):
    """用等价的向量化因果滚动窗口计算包含自身的 Z-Score，写入 keyScaled。"""
    s = df[key].astype(np.float64)
    mean = s.rolling(window=window_size).mean()
    std = s.rolling(window=window_size).std(ddof=1)
    scaled = np.where(std.isna(), np.nan, np.where(std == 0, 0.0, (s - mean) / std))
    df[key + "Scaled"] = scaled
    return df


def apply_log_realtime_zscore(df, window_size, key):
    """log1p 后做因果滚动 Z-Score，写入 keyLogScaled（对应原 LOGZSCOREStand）。"""
    s = pd.Series(np.log1p(df[key].to_numpy(dtype=np.float64)), index=df.index)
    mean = s.rolling(window=window_size).mean()
    std = s.rolling(window=window_size).std(ddof=1)
    scaled = np.where(std.isna(), np.nan, np.where(std == 0, 0.0, (s - mean) / std))
    df[key + "LogScaled"] = scaled
    return df


def stand_features(kline_df, window_size, include_time=False):
    kline_df["date"] = pd.to_datetime(kline_df["date"])
    for key in ("open", "high", "low", "close"):
        apply_realtime_rolling_zscore(kline_df, window_size, key)
    if include_time:
        CSNStand(kline_df, Type.MONTH, "date")
        CSNStand(kline_df, Type.DAY, "date")
        CSNStand(kline_df, Type.HOUR, "date")
    apply_log_realtime_zscore(kline_df, window_size, "volume")
    kline_df.drop(kline_df.index[0:window_size], inplace=True)
    kline_df.reset_index(drop=True, inplace=True)
    return kline_df


RETURN_FEATURE_COLUMNS = [
    "openRet",
    "highRet",
    "lowRet",
    "closeRet",
    "volumeLogScaled",
]


def build_return_features(kline_df, vol_window=30, include_time=False, clip_ret=0.15):
    """构建平稳对数收益率特征，避免滚动 Z-Score 逆向还原边界崩溃。

    特征定义 (均为当前 bar t 可观测的因果特征):
    - openRet  = log(open_t / close_{t-1})
    - highRet  = log(high_t / close_{t-1})
    - lowRet   = log(low_t / close_{t-1})
    - closeRet = log(close_t / close_{t-1})
    - volumeLogScaled = log1p(volume) 的滚动 Z-Score
    """
    df = kline_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    prev_close = df["close"].shift(1)
    for key in ("open", "high", "low", "close"):
        ratio = df[key].astype(np.float64) / prev_close.astype(np.float64)
        ret = np.log(np.clip(ratio, 1e-8, None))
        if clip_ret is not None:
            ret = np.clip(ret, -clip_ret, clip_ret)
        df[key + "Ret"] = ret
    apply_log_realtime_zscore(df, vol_window, "volume")
    if include_time:
        CSNStand(df, Type.MONTH, "date")
        CSNStand(df, Type.DAY, "date")
        CSNStand(df, Type.HOUR, "date")
    df.drop(df.index[0:vol_window], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def restore_return_predictions(predictions, current_close, close_feat_idx=3):
    """将模型预测的未来单步对数收益率序列还原为预测价格路径。"""
    close_rets = np.asarray(predictions[:, close_feat_idx], dtype=np.float64)
    # 限幅防止极端输出溢出
    close_rets = np.clip(close_rets, -0.5, 0.5)
    cum_rets = np.cumsum(close_rets)
    return {"close": float(current_close) * np.exp(cum_rets)}


def restore_predictions_included_self(predictions, raw_df, window_size, price_keys):
    pred_len = predictions.shape[0]
    result = {key: np.zeros(pred_len) for key in price_keys}
    restorers = {}
    for key in price_keys:
        restorer = IncludedSelfZScoreRestorerFixed(window=window_size)
        history = raw_df[key].to_numpy(dtype=np.float64)[-(window_size - 1):]
        for price in history:
            restorer.push_history(float(price))
        restorers[key] = restorer

    for day in range(pred_len):
        for key, feat_idx in price_keys.items():
            zscore = float(predictions[day, feat_idx])
            try:
                ori_value = restorers[key].restore_today_value(zscore)
            except ValueError:
                ori_value = None
            if ori_value is None:
                ori_value = restorers[key].history_window[-1]
            result[key][day] = ori_value
            restorers[key].push_history(float(ori_value))
    return result