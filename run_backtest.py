"""
run_backtest.py — Backtest Runner for the Event-Driven Backtesting Engine.

Wires all components, runs the simulation, and prints a results summary.

Usage (CLI):
    python run_backtest.py
    python run_backtest.py --symbols AAPL MSFT --cash 50000
    python run_backtest.py --symbols AAPL --short 5 --long 20 --qty 100

Usage (import):
    from run_backtest import run_backtest
    results = run_backtest(symbols=['AAPL'], initial_cash=100_000)
    print(results)
"""

import argparse
import os
import sys
from typing import Optional

# Resolve the pipeline path relative to this file
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_PIPELINE_ROOT = os.path.abspath(
    os.path.join(_PROJECT_ROOT, "..", "Backtester-Oriented-Market-Data-Pipeline")
)
if _PIPELINE_ROOT not in sys.path:
    sys.path.insert(0, _PIPELINE_ROOT)

from engine.data_handler   import DataHandler
from engine.engine         import Engine
from engine.execution      import SimulatedExecutionEngine
from engine.metrics        import MetricsResult
from engine.order_manager  import (
    FixedSizeOrderManager,
    PercentageOrderManager,
    RiskBasedOrderManager,
)
from engine.portfolio      import Portfolio
from engine.strategy       import MovingAverageCrossover, build_strategy
from engine.config         import BacktestConfig


# ---------------------------------------------------------------------------
# Core runner function (importable)
# ---------------------------------------------------------------------------

def run_backtest(
    symbols:      list,
    data_dir:     str   = None,
    initial_cash: float = 100_000.0,
    short_window: int   = 5,
    long_window:  int   = 20,
    quantity:     int   = 100,
) -> MetricsResult:
    """
    Run a full backtest and return performance metrics.

    Args:
        symbols      : List of ticker symbols to backtest.
        data_dir     : Path to the directory containing Parquet files.
                       Defaults to the pipeline's data/ directory.
        initial_cash : Starting capital in dollars.
        short_window : Fast MA window for the strategy.
        long_window  : Slow MA window for the strategy.
        quantity     : Fixed order size in units.

    Returns:
        MetricsResult — total return, Sharpe ratio, max drawdown, etc.

    Raises:
        ValueError       : If components are misconfigured.
        FileNotFoundError: If Parquet files are missing.
    """
    if data_dir is None:
        data_dir = os.path.join(_PIPELINE_ROOT, "data")

    # -- Instantiate components --
    data_handler     = DataHandler(symbols=symbols, data_dir=data_dir)
    strategy         = MovingAverageCrossover(short_window=short_window,
                                              long_window=long_window)
    order_manager    = FixedSizeOrderManager(quantity=quantity)
    execution_engine = SimulatedExecutionEngine(next_bar_pricing=True)   # fill at the next bar's open, as the API does
    portfolio        = Portfolio(initial_cash=initial_cash)

    # -- Print run configuration --
    print("\n" + "=" * 50)
    print("  Event-Driven Backtesting Engine")
    print("=" * 50)
    print(f"  Symbols      : {data_handler.symbols}")
    print(f"  Total bars   : {data_handler.bar_count}")
    print(f"  Strategy     : {strategy!r}")
    print(f"  Order size   : {quantity} units")
    print(f"  Initial cash : ${initial_cash:,.2f}")
    print("=" * 50)

    # -- Run --
    engine  = Engine(data_handler, strategy, order_manager,
                     execution_engine, portfolio)
    results = engine.run()

    # -- Print trade summary --
    history = portfolio.history
    if history:
        print(f"\n  Trades executed : {len(history)}")
        print(f"  Final positions : {portfolio.positions}")
    else:
        print("\n  No trades executed (strategy did not trigger).")
        print("  Tip: try a shorter --long window or more historical data.")

    # -- Print metrics --
    print(results)

    return results


# ---------------------------------------------------------------------------
# Config-based runner (FastAPI entry point)
# ---------------------------------------------------------------------------

def run_backtest_from_config(
    config:        BacktestConfig,
    emit_callback: callable = None,
    data_dir:      str = None,
    shutdown_event: Optional[object] = None, # threading.Event
) -> MetricsResult:
    """
    Run a full backtest from a BacktestConfig object.

    This is the primary entry point for the FastAPI backend.

    Args:
        config        : Validated BacktestConfig object.
        emit_callback : Optional callback for live streaming events.
        data_dir      : Path to Parquet data directory. Defaults to pipeline data/.
        shutdown_event: Optional threading.Event to abort execution early.

    Returns:
        MetricsResult — full performance summary.
    """
    config.validate()

    if data_dir is None:
        data_dir = os.path.join(_PIPELINE_ROOT, "data")

    data_handler     = DataHandler(
        symbols=config.symbols,
        data_dir=data_dir,
        include_dividends=config.include_dividends,
        start_date=config.start_date,
        end_date=config.end_date,
    )
    strategy         = build_strategy({
        "type":       config.strategy.type,
        "parameters": config.strategy.parameters,
        "python_code": config.strategy.python_code,
    })
    # partial_fills: a BUY sized on the signal bar can cost more at the next open;
    # fill what the account can afford instead of dropping the whole order.
    portfolio        = Portfolio(initial_cash=config.initial_capital, partial_fills=True)
    portfolio.configure_costs(
        commission_model = config.commission_model,
        commission_value = config.commission_value,
        slippage_bps     = config.slippage_bps,
    )
    # Enable next-bar pricing to prevent lookahead bias in API backtests
    execution_engine = SimulatedExecutionEngine(next_bar_pricing=True)

    # Shared risk controls: per-position cap, and 1% cash headroom for gaps/costs.
    risk_kwargs = {"max_position_pct": config.max_position_pct, "cash_buffer": 0.01}

    # Wire up the correct order manager based on position_sizing config
    if config.position_sizing == "fixed":
        order_manager = FixedSizeOrderManager(
            quantity=int(config.position_size), portfolio=portfolio, **risk_kwargs,
        )
    elif config.position_sizing == "percentage":
        # config.position_size is a user-facing percentage (0–100).
        # PercentageOrderManager.percent_of_equity expects a fraction (0–1].
        # See engine/config.py "CONTRACT" comment for the full API decision.
        order_manager = PercentageOrderManager(
            percent_of_equity=config.position_size / 100.0,
            portfolio=portfolio,
            **risk_kwargs,
        )
    else:  # risk_based — default, driven by the slider
        order_manager = RiskBasedOrderManager(
            risk_per_trade=config.risk_per_trade,
            stop_fraction=config.stop_fraction,
            portfolio=portfolio,
            **risk_kwargs,
        )

    engine = Engine(
        data_handler=data_handler,
        strategy=strategy,
        order_manager=order_manager,
        execution_engine=execution_engine,
        portfolio=portfolio,
        emit_callback=emit_callback,
        interval=config.interval,
        benchmark_symbol=config.benchmark_symbol,
        shutdown_event=shutdown_event,
        liquidate_at_end=config.liquidate_at_end,
    )

    return engine.run()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Event-Driven Backtesting Engine — Backtest Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--symbols", nargs="+", default=[],
        help="Ticker symbols to backtest. Defaults to all available.",
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Path to Parquet data directory. Defaults to pipeline data/.",
    )
    parser.add_argument(
        "--cash", type=float, default=100_000.0,
        help="Starting capital in dollars.",
    )
    parser.add_argument(
        "--short", type=int, default=5,
        help="Short moving average window.",
    )
    parser.add_argument(
        "--long", type=int, default=20,
        help="Long moving average window.",
    )
    parser.add_argument(
        "--qty", type=int, default=100,
        help="Fixed order quantity in units.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_backtest(
        symbols      = args.symbols,
        data_dir     = args.data_dir,
        initial_cash = args.cash,
        short_window = args.short,
        long_window  = args.long,
        quantity     = args.qty,
    )
