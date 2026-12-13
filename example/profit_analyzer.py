import argparse
import sys
import pandas as pd


def parse_and_aggregate(file_path: str, period: str, days: int = 7, fill_empty: bool = False) -> pd.DataFrame:
    """
    解析包含 date 和 profit 列的 CSV 文件，并按指定周期统计 profit 总和及交易次数。

    参数:
        file_path (str): CSV 文件路径
        period (str): 统计周期类型，支持 'days' (n天), 'week' (自然周), 'month' (自然月)
        days (int): 当 period='days' 时的天数 n
        fill_empty (bool): 是否保留无交易数据的空周期（填充为 0）

    返回:
        pd.DataFrame: 包含周期标签、总利润 (total_profit) 和记录数 (trade_count) 的结果表
    """
    df = pd.read_csv(file_path)

    if "date" not in df.columns or "profit" not in df.columns:
        raise ValueError("CSV 文件必须包含 'date' 和 'profit' 列。")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if period == "days":
        if days <= 0:
            raise ValueError("天数 n 必须为正整数。")
        freq = f"{days}D"
        # origin='start_day' 确保从首条记录所在日期的 00:00:00 开始按每 n 天划分
        grouped = df.resample(freq, on="date", origin="start_day")["profit"].agg(
            total_profit="sum",
            trade_count="count"
        )
        if not fill_empty:
            grouped = grouped[grouped["trade_count"] > 0]
        result = grouped.reset_index()
        result["period_end"] = result["date"] + pd.Timedelta(days=days - 1)
        result["period"] = (
            result["date"].dt.strftime("%Y-%m-%d")
            + " ~ "
            + result["period_end"].dt.strftime("%Y-%m-%d")
        )
        result = result[["period", "total_profit", "trade_count"]]

    elif period == "week":
        # 自然周：周一至周日 (W-MON 标记为周一)
        grouped = df.resample("W-MON", on="date", label="left", closed="left")["profit"].agg(
            total_profit="sum",
            trade_count="count"
        )
        if not fill_empty:
            grouped = grouped[grouped["trade_count"] > 0]
        result = grouped.reset_index()
        iso_cal = result["date"].dt.isocalendar()
        week_end = result["date"] + pd.Timedelta(days=6)
        result["period"] = (
            iso_cal["year"].astype(str)
            + "-W"
            + iso_cal["week"].astype(str).str.zfill(2)
            + " ("
            + result["date"].dt.strftime("%Y-%m-%d")
            + " ~ "
            + week_end.dt.strftime("%Y-%m-%d")
            + ")"
        )
        result = result[["period", "total_profit", "trade_count"]]

    elif period == "month":
        # 自然月 (MS 表示月初)
        grouped = df.resample("MS", on="date")["profit"].agg(
            total_profit="sum",
            trade_count="count"
        )
        if not fill_empty:
            grouped = grouped[grouped["trade_count"] > 0]
        result = grouped.reset_index()
        result["period"] = result["date"].dt.strftime("%Y-%m")
        result = result[["period", "total_profit", "trade_count"]]

    else:
        raise ValueError(f"不支持的周期类型: {period}。请使用 'days', 'week' 或 'month'。")

    result["total_profit"] = result["total_profit"].round(6)
    return result


def main():
    parser = argparse.ArgumentParser(description="按指定周期（n天、自然周、自然月）统计 CSV 中的 profit 值")
    parser.add_argument("file", help="输入的 CSV 文件路径")
    parser.add_argument(
        "-p", "--period",
        choices=["days", "week", "month"],
        default="month",
        help="统计周期: days (每n天), week (自然周), month (自然月)，默认为 month"
    )
    parser.add_argument(
        "-n", "--days",
        type=int,
        default=7,
        help="当 period 为 days 时，指定间隔天数 n，默认为 7"
    )
    parser.add_argument(
        "--fill-empty",
        action="store_true",
        help="是否显示没有交易记录的空周期（默认隐藏）"
    )
    parser.add_argument(
        "-o", "--output",
        help="可选：将统计结果导出为新的 CSV 文件路径"
    )

    args = parser.parse_args()

    try:
        res_df = parse_and_aggregate(
            file_path=args.file,
            period=args.period,
            days=args.days,
            fill_empty=args.fill_empty
        )
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    print(res_df.to_string(index=False))
    print("-" * 45)
    print(f"总计周期数: {len(res_df)} | 总交易笔数: {res_df['trade_count'].sum()} | 累计总利润: {res_df['total_profit'].sum():.6f}")

    if args.output:
        res_df.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
