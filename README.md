# Event-Driven Backtesting Engine

A small backtesting engine in Python. It replays historical prices one bar at a time as events, so a strategy can only use information that existed at that moment.

It is the engine behind the [Strategy Research Platform](https://github.com/khushal0811/strategy-research-platform), and it reads data produced by the [Market Data Pipeline](https://github.com/khushal0811/Backtester-Oriented-Market-Data-Pipeline). It is a learning project, not a production trading system.

## How it works

```text
DataHandler -> MarketEvent -> Strategy -> SignalEvent -> OrderManager
     -> OrderEvent -> ExecutionEngine -> FillEvent -> Portfolio
```

For each bar, the engine puts the market event on a queue and processes the queue until it is empty. Then it moves to the next bar. That is what keeps everything in time order.

| Part | Job |
| --- | --- |
| `data_handler.py` | Loads Parquet files and yields market and dividend events in timestamp order |
| `strategy.py` | Strategies turn bars into buy or sell signals |
| `order_manager.py` | Turns signals into sized orders (fixed shares, percent of equity, or risk per trade) |
| `execution.py` | Fills orders. With next-bar pricing, an order placed on bar t fills at the open of bar t+1 |
| `portfolio.py` | Cash, positions, FIFO cost basis, commission, slippage, completed trades, dividends |
| `metrics.py` | Return, CAGR, Sharpe, Sortino, volatility, drawdown, win rate, profit factor, beta |
| `engine.py` | The loop that ties these together |

## Behavior worth knowing

- **Long only.** No short selling.
- **Fills never exceed your cash.** An order that costs more at the next open is reduced to what is affordable. If nothing is affordable it is rejected and counted in the results, not silently ignored.
- **Position cap.** `max_position_pct` (default 20% of equity) stops a sizing rule from putting the whole account in one stock.
- **Costs.** Commission (flat, per share, or percent) and slippage in basis points are included in the fill price and in trade P&L.
- **Dividends** are credited as cash to positions held on the ex-date. Prices must therefore not be dividend-adjusted (the pipeline stores them that way).
- **Round trips.** `total_trades` counts completed buy-then-sell pairs. Positions still open at the end are reported separately, or closed on the last bar with `liquidate_at_end`.
- **Annualization depends on the interval**, for example 252 bars a year for daily data and 252 x 78 for 5-minute data.
- **Excess return vs benchmark** is strategy return minus benchmark return. `beta` and `jensens_alpha` are reported separately.

## Strategies

Moving average crossover, momentum, mean reversion, RSI, MACD, breakout, Bollinger bands, dual momentum, trend following, and volume-weighted mean reversion. Strategies are built only from this fixed set, with typed parameters; the engine never runs user-supplied code.

## Setup

```bash
git clone https://github.com/khushal0811/Event-Driven-Backtesting-Engine.git
git clone https://github.com/khushal0811/Backtester-Oriented-Market-Data-Pipeline.git
cd Event-Driven-Backtesting-Engine
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e ../Backtester-Oriented-Market-Data-Pipeline
```

Download some data with the pipeline first (see its README), then:

```bash
python run_backtest.py --symbols AAPL MSFT --cash 50000
```

The command line runs a moving average crossover (`--short`, `--long`, `--qty`). For anything else, use the Python API.

```python
from engine.config import BacktestConfig, StrategyConfig
from run_backtest import run_backtest_from_config

config = BacktestConfig(
    symbols=["AAPL", "MSFT"],
    strategy=StrategyConfig(type="rsi", parameters={}),
    start_date="2022-01-01",
    end_date="2024-12-31",
    initial_capital=100_000,
    position_sizing="percentage",   # "fixed" | "percentage" | "risk_based"
    position_size=10.0,             # 10% of equity per position
    commission_model="flat",
    commission_value=1.0,
    slippage_bps=5.0,
    benchmark_symbol="SPY",
)
print(run_backtest_from_config(config))
```

## Walk-forward validation

Tuning parameters on the same dates you report results for flatters the result. `engine/walkforward.py` checks for that. It cuts the date range into consecutive train and test windows, picks the best parameters on each train window, then runs those parameters unchanged on the test window that follows.

```python
from engine.walkforward import walk_forward

result = walk_forward(
    config,                                   # the BacktestConfig whose dates are cut into folds
    {"short_window": [5, 10], "long_window": [20, 50]},
    train_days=730, test_days=182,            # calendar days
    objective="sharpe_ratio",
    embargo_days=0,                           # optional gap between train and test
)
print(result.summary())
```

Grid names must be constructor arguments of the strategy; combinations the strategy rejects (for example `short_window >= long_window`) are skipped, and grids over `max_combos` (200) are refused before anything runs. `on_progress`, `on_fold` and `shutdown_event` let a caller stream progress and cancel a run. `result.top_combinations(n)` ranks combinations, and `result.warnings` / `unused_tail_days` flag short ranges. The web app exposes all of this as the Optimizer tab. There, instead of train and test days, you give a number of folds and a train-to-test ratio, and the server turns them into windows that tile the date range.

Read the test-window numbers and the gap between train and test (`objective_degradation`). Each window is a fresh run, so indicators warm up inside it, and the stitched return compounds test windows as if capital carried over.

## Tests

```bash
pytest
```

The tests that need downloaded market data are skipped when it is missing. `tests/test_correctness.py` and `tests/test_timing_and_walkforward.py` use synthetic data. They check rejected fills, cash limits, cost accounting, that an order decided on one bar fills at the next bar's open through the whole engine, that every built-in strategy sells, and walk-forward windows.

## Limitations

- No volume limits or market impact: fills assume you can always trade at the open.
- Intraday data works but is less tested than daily.
- Results depend on Yahoo Finance data quality.

## License

MIT
