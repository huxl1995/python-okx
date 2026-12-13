import argparse
import pandas as pd
import numpy as np


def analyze_equity_csv(file_path, initial_capital=100000.0, risk_free_rate=0.0):
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    df["equity"] = initial_capital + df["clear_money"].astype(float)
    df["period_return"] = df["equity"].pct_change()

    # 自动根据时间戳推断实际天数与年化周期数（如 12h 周期对应 730 期/年）
    total_days = max((df["date"].iloc[-1] - df["date"].iloc[0]).total_seconds() / 86400.0, 1e-6)
    median_step_hours = df["date"].diff().dropna().dt.total_seconds().median() / 3600.0
    periods_per_year = (365.0 * 24.0) / median_step_hours if median_step_hours > 0 else 365.0

    total_return = (df["equity"].iloc[-1] / initial_capital) - 1.0
    annual_return = (1.0 + total_return) ** (365.0 / total_days) - 1.0

    df["cum_max"] = df["equity"].cummax()
    df["drawdown"] = (df["equity"] - df["cum_max"]) / df["cum_max"]
    max_drawdown = abs(df["drawdown"].min())

    period_rf = risk_free_rate / periods_per_year
    excess_return = df["period_return"].dropna() - period_rf
    std = excess_return.std()
    sharpe_ratio = np.sqrt(periods_per_year) * (excess_return.mean() / std) if std > 0 else np.nan
    calmar_ratio = annual_return / max_drawdown if max_drawdown != 0 else np.nan

    print(f"文件: {file_path}")
    print(f"回测周期: {df['date'].iloc[0]} 至 {df['date'].iloc[-1]} (共 {total_days:.1f} 天, {len(df)} 条记录, 年化期数 {periods_per_year:.0f})")
    print(f"累计净盈利: {df['clear_money'].iloc[-1]:.2f}")
    print(f"累计收益率: {total_return:.2%}")
    print(f"年化收益率: {annual_return:.2%}")
    print(f"最大回撤 (Max Drawdown): {max_drawdown:.2%}")
    print(f"年化夏普比率 (Sharpe Ratio): {sharpe_ratio:.4f}")
    print(f"卡玛比率 (Calmar Ratio): {calmar_ratio:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="回测净值曲线绩效分析")
    parser.add_argument(
        "file",
        nargs="?",
        default="180_38_12h_100_15_30_3_0.0005_not_reuse_future_rtz_money.csv",
        help="money CSV 文件路径",
    )
    parser.add_argument("--capital", type=float, default=100000.0, help="初始本金")
    args = parser.parse_args()
    analyze_equity_csv(args.file, initial_capital=args.capital)
