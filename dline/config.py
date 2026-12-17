"""
统一配置加载模块：从 TOML 配置文件（默认 config/strategy.toml）读取并校验实盘与回测参数。
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Tuple

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # Python 3.9 / 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "strategy.toml"


def _resolve_project_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (ROOT / path)


@dataclass(frozen=True)
class StrategyConfig:
    # [market]
    symbol: str
    interval: str
    limit: int

    # [model]
    strategy_mode: str
    seq_len: int
    window_size: int
    pred_len: int
    ridge_alpha: float
    init_epochs: int
    per_epochs: int
    lr: float
    weight_decay: float
    seed: int

    # [trading]
    notional_usdt: Decimal
    qty_step: Decimal
    price_precision: int
    signal_threshold: float
    stop_market_rate: float
    take_profit_rate: float
    use_take_profit: bool
    use_trailing_stop: bool
    trailing_stop_rate: float
    use_trailing_take_profit: bool
    trailing_tp_activation_rate: float
    trailing_tp_callback_rate: float
    trade_fee_rate: float

    # [kelly]
    use_kelly: bool
    kelly_mode: str
    kelly_fraction: float
    kelly_lookback: int | None
    kelly_min_trades: int
    kelly_default_fraction: float
    kelly_min_fraction: float
    kelly_max_fraction: float
    use_live_balance: bool

    # [live]
    live_label: str
    order_poll_interval_sec: int
    order_poll_max_retries: int
    schedule_times: Tuple[str, ...]

    # [simulation]
    sim_source: str
    sim_csv_path: Path
    sim_output_dir: Path
    sim_label: str
    sim_save_csv: bool
    sim_verbose: bool

    # 配置文件路径记录
    config_path: Path


def load_strategy_config(config_path: Path | str | None = None) -> StrategyConfig:
    """读取并校验 TOML 策略配置文件，返回不可变 StrategyConfig 对象。"""
    path = _resolve_project_path(str(config_path)) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with path.open("rb") as fp:
        raw = tomllib.load(fp)

    market = raw.get("market", {})
    model = raw.get("model", {})
    trading = raw.get("trading", {})
    kelly = raw.get("kelly", {})
    live = raw.get("live", {})
    sim = raw.get("simulation", {})

    raw_lookback = int(kelly.get("kelly_lookback", 0))
    kelly_lookback = raw_lookback if raw_lookback > 0 else None

    cfg = StrategyConfig(
        # [market]
        symbol=str(market.get("symbol", "BTCUSDT")),
        interval=str(market.get("interval", "12h")),
        limit=int(market.get("limit", 800)),
        # [model]
        strategy_mode=str(model.get("strategy_mode", "return_ridge")),
        seq_len=int(model.get("seq_len", 30)),
        window_size=int(model.get("window_size", 30)),
        pred_len=int(model.get("pred_len", 3)),
        ridge_alpha=float(model.get("ridge_alpha", 10.0)),
        init_epochs=int(model.get("init_epochs", 40)),
        per_epochs=int(model.get("per_epochs", 5)),
        lr=float(model.get("lr", 1e-3)),
        weight_decay=float(model.get("weight_decay", 1e-2)),
        seed=int(model.get("seed", 38)),
        # [trading]
        notional_usdt=Decimal(str(trading.get("notional_usdt", "2000"))),
        qty_step=Decimal(str(trading.get("qty_step", "0.001"))),
        price_precision=int(trading.get("price_precision", 1)),
        signal_threshold=float(trading.get("signal_threshold", 0.008)),
        stop_market_rate=float(trading.get("stop_market_rate", 0.10)),
        take_profit_rate=float(trading.get("take_profit_rate", 0.16)),
        use_take_profit=bool(trading.get("use_take_profit", False)),
        use_trailing_stop=bool(trading.get("use_trailing_stop", False)),
        trailing_stop_rate=float(trading.get("trailing_stop_rate", 0.12)),
        use_trailing_take_profit=bool(trading.get("use_trailing_take_profit", False)),
        trailing_tp_activation_rate=float(trading.get("trailing_tp_activation_rate", 0.10)),
        trailing_tp_callback_rate=float(trading.get("trailing_tp_callback_rate", 0.04)),
        trade_fee_rate=float(trading.get("trade_fee_rate", 0.0005)),
        # [kelly]
        use_kelly=bool(kelly.get("use_kelly", True)),
        kelly_mode=str(kelly.get("kelly_mode", "trading")),
        kelly_fraction=float(kelly.get("kelly_fraction", 0.5)),
        kelly_lookback=kelly_lookback,
        kelly_min_trades=int(kelly.get("kelly_min_trades", 10)),
        kelly_default_fraction=float(kelly.get("kelly_default_fraction", 0.5)),
        kelly_min_fraction=float(kelly.get("kelly_min_fraction", 0.1)),
        kelly_max_fraction=float(kelly.get("kelly_max_fraction", 1.0)),
        use_live_balance=bool(kelly.get("use_live_balance", False)),
        # [live]
        live_label=str(live.get("label", "future_rtz")),
        order_poll_interval_sec=int(live.get("order_poll_interval_sec", 10)),
        order_poll_max_retries=int(live.get("order_poll_max_retries", 12)),
        schedule_times=tuple(str(t) for t in live.get("schedule_times", ["08:01", "20:01"])),
        # [simulation]
        sim_source=str(sim.get("source", "csv")),
        sim_csv_path=_resolve_project_path(str(sim.get("csv_path", "binanace/future/klines_12h_all.csv"))),
        sim_output_dir=_resolve_project_path(str(sim.get("output_dir", "example"))),
        sim_label=str(sim.get("label", "sim_rtz")),
        sim_save_csv=bool(sim.get("save_csv", True)),
        sim_verbose=bool(sim.get("verbose", False)),
        config_path=path,
    )

    if cfg.strategy_mode not in ("return_ridge", "return_dlinear", "zscore"):
        raise ValueError(f"Unsupported strategy_mode: {cfg.strategy_mode}")
    if cfg.kelly_mode not in ("trading", "classic"):
        raise ValueError(f"Unsupported kelly_mode: {cfg.kelly_mode}")
    if cfg.limit < cfg.window_size + cfg.seq_len + cfg.pred_len:
        raise ValueError(
            f"limit ({cfg.limit}) must be >= window_size + seq_len + pred_len "
            f"({cfg.window_size + cfg.seq_len + cfg.pred_len})"
        )
    if cfg.kelly_fraction <= 0:
        raise ValueError("kelly_fraction must be > 0")
    if cfg.kelly_min_fraction < 0 or cfg.kelly_max_fraction < cfg.kelly_min_fraction:
        raise ValueError("Require 0 <= kelly_min_fraction <= kelly_max_fraction")
    if cfg.stop_market_rate < 0:
        raise ValueError("stop_market_rate must be >= 0")
    if cfg.use_trailing_stop and not (0.0 < cfg.trailing_stop_rate < 1.0):
        raise ValueError("trailing_stop_rate must be in (0, 1) when use_trailing_stop is True")
    if cfg.use_trailing_take_profit:
        if cfg.trailing_tp_activation_rate <= 0:
            raise ValueError("trailing_tp_activation_rate must be > 0 when use_trailing_take_profit is True")
        if not (0.0 < cfg.trailing_tp_callback_rate < 1.0):
            raise ValueError("trailing_tp_callback_rate must be in (0, 1) when use_trailing_take_profit is True")

    return cfg
