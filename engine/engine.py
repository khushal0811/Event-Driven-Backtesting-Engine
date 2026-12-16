"""
engine.py — Main event loop for the backtesting engine.

Wires all components together and drives the simulation.

Event routing:
  MarketEvent   → Strategy.on_market_event()
  SignalEvent   → OrderManager.on_signal_event()
  OrderEvent    → ExecutionEngine.on_order_event()
  FillEvent     → Portfolio.on_fill_event()
  DividendEvent → Portfolio.on_dividend_event()

Additionally, on every MarketEvent:
  - ExecutionEngine.update_price()   (keeps fill prices current)
  - Portfolio.update_market_value()  (keeps holdings value current)

Loop invariant:
  One event is pulled from the DataHandler at a time.
  The queue is fully drained before the next event is consumed.
  This preserves strict temporal ordering — no future information leaks.
"""

import threading
from typing import Callable, Dict, Optional

from engine.data_handler   import DataHandler
from engine.event_queue    import EventQueue
from engine.events         import EventType, MarketEvent, OrderSide, SignalType
from engine.execution      import ExecutionEngine
from engine.metrics        import MetricsResult, compute_metrics
from engine.order_manager  import DROPPED_OUTCOMES, OrderManager
from engine.portfolio      import FillResult, Portfolio
from engine.strategy       import Strategy


class Engine:
    """
    Drives the event-driven backtest simulation.

    Args:
        data_handler     : Source of MarketEvents and DividendEvents (DataHandler instance).
        strategy         : Strategy that converts MarketEvents → SignalEvents.
        order_manager    : Converts SignalEvents → OrderEvents.
        execution_engine : Converts OrderEvents → FillEvents.
        portfolio        : Tracks cash, positions, and equity curve.
        emit_callback    : Optional callback for live streaming progress/trade/dividend events.
        emit_frequency   : Emit progress every N bars (default: 10).

    Usage:
        engine = Engine(data_handler, strategy, order_manager,
                        execution_engine, portfolio)
        results = engine.run()
        print(results)
    """

    def __init__(
        self,
        data_handler:     DataHandler,
        strategy:         Strategy,
        order_manager:    OrderManager,
        execution_engine: ExecutionEngine,
        portfolio:        Portfolio,
        emit_callback:    Optional[Callable[[dict], None]] = None,
        emit_frequency:   int = 10,
        interval:         str = "1d",
        benchmark_symbol: Optional[str] = None,
        shutdown_event:   Optional[threading.Event] = None,
        liquidate_at_end: bool = False,
    ) -> None:
        self._data        = data_handler
        self._strategy    = strategy
        self._orders      = order_manager
        self._execution   = execution_engine
        self._portfolio   = portfolio
        self._queue       = EventQueue()
        self._emit        = emit_callback or (lambda msg: None)
        self._emit_freq   = emit_frequency
        self._current_timestamp = None
        self._interval    = interval
        self._benchmark_symbol = benchmark_symbol
        self._shutdown_event = shutdown_event
        self._liquidate_at_end = liquidate_at_end

        # Run diagnostics, reported with the metrics so nothing is dropped silently.
        self._rejected_orders = 0
        self._dropped_signals = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> MetricsResult:
        """
        Execute the backtest and return performance metrics.

        For each event from the DataHandler:
          1. If MarketEvent: update price registers (ExecutionEngine + Portfolio).
          2. Enqueue the event.
          3. Drain the queue fully — each event is routed to its handler,
             which may enqueue further downstream events.
          4. Move to the next event only when the queue is empty.
          5. Emit progress updates every N bars via the callback.

        DividendEvents skip price updates and go directly to the queue.

        Returns:
            MetricsResult with total return, Sharpe ratio, max drawdown, and more.
        """
        bars_processed = 0
        total_bars     = self._data.bar_count
        current_timestamp = None

        for event in self._data:
            if self._shutdown_event and self._shutdown_event.is_set():
                print("[Engine] Shutdown event detected — terminating backtest execution.")
                break

            if isinstance(event, MarketEvent):
                # If the timestamp changes, snapshot the portfolio for the PREVIOUS timestamp
                if current_timestamp is not None and event.timestamp != current_timestamp:
                    self._portfolio.record_bar_snapshot(current_timestamp)
                
                current_timestamp = event.timestamp
                self._current_timestamp = event.timestamp
                
                # Keep price registers current before any routing (pass event queue for next-bar fills)
                try:
                    self._execution.update_price(event, self._queue)
                except TypeError:
                    self._execution.update_price(event)
                self._portfolio.update_last_price(event.symbol, event.price)

                # Seed the queue with this bar's MarketEvent
                self._queue.put(event)

                # Drain — order matters: Market → Signal → Order → Fill
                while not self._queue.empty():
                    queued_event = self._queue.get()
                    self._route(queued_event)

                bars_processed += 1

                # Emit progress update every N bars
                if bars_processed % self._emit_freq == 0 or bars_processed == total_bars:
                    self._emit({
                        "type":      "progress",
                        "bar":       bars_processed,
                        "total":     total_bars,
                        "percent":   round((bars_processed / total_bars) * 100, 1),
                        "equity":    round(self._portfolio.total_value, 2),
                        "timestamp": event.timestamp.isoformat(),
                    })
            else:
                # DividendEvent — skip price update, route directly
                self._queue.put(event)
                while not self._queue.empty():
                    queued_event = self._queue.get()
                    self._route(queued_event)

        # Optional close-out: sell every open position at the last price, so each
        # buy becomes a completed round trip. Costs and slippage apply as usual.
        if self._liquidate_at_end and current_timestamp is not None:
            for result in self._portfolio.liquidate_all(current_timestamp):
                if result.accepted:
                    self._emit_trade(result, current_timestamp, reason="end_of_backtest")

        # Record the final bar snapshot
        if current_timestamp is not None:
            self._portfolio.record_bar_snapshot(current_timestamp)

        # Compute benchmark return if benchmark_symbol is provided
        benchmark_return = None
        benchmark_closes = None
        if self._benchmark_symbol:
            try:
                import pandas as pd
                import os
                import sys
                
                try:
                    from market_data.storage import load_from_parquet, load_dividends_from_parquet
                except ImportError:
                    pipeline_path = os.environ.get("PIPELINE_PATH")
                    if pipeline_path and pipeline_path not in sys.path:
                        sys.path.insert(0, pipeline_path)
                    else:
                        _PIPELINE_ROOT = os.path.abspath(
                            os.path.join(os.path.dirname(__file__), "..", "..",
                                         "Backtester-Oriented-Market-Data-Pipeline")
                        )
                        if _PIPELINE_ROOT not in sys.path:
                            sys.path.insert(0, _PIPELINE_ROOT)
                    from market_data.storage import load_from_parquet, load_dividends_from_parquet
                
                bench_df = load_from_parquet(self._benchmark_symbol, self._data._data_dir)
                
                if self._portfolio.bar_history and not bench_df.empty:
                    start_ts = pd.to_datetime(self._portfolio.bar_history[0].timestamp, utc=True)
                    end_ts = pd.to_datetime(self._portfolio.bar_history[-1].timestamp, utc=True)
                    
                    bench_df["timestamp"] = pd.to_datetime(bench_df["timestamp"], utc=True)
                    bench_df = bench_df[(bench_df["timestamp"] >= start_ts) & (bench_df["timestamp"] <= end_ts)]
                    
                    if not bench_df.empty:
                        bench_df = bench_df.sort_values("timestamp")
                        initial_price = float(bench_df.iloc[0]["close"])
                        final_price = float(bench_df.iloc[-1]["close"])
                        if initial_price > 0:
                            price_return = (final_price - initial_price) / initial_price

                            # Benchmark closes aligned to the equity curve, for beta/alpha.
                            try:
                                idx = pd.to_datetime(
                                    [snap.timestamp for snap in self._portfolio.bar_history],
                                    utc=True,
                                )
                                series = pd.Series(
                                    bench_df["close"].astype(float).values,
                                    index=pd.DatetimeIndex(bench_df["timestamp"]),
                                ).sort_index()
                                series = series[~series.index.duplicated(keep="last")]
                                benchmark_closes = series.reindex(idx, method="ffill").tolist()
                            except Exception:
                                benchmark_closes = None

                            # Include dividends in benchmark return for fair alpha comparison.
                            # Without this, alpha is inflated because the strategy return includes
                            # dividends but the benchmark return is price-only (~1.5-2%/yr for SPY).
                            dividend_yield = 0.0
                            try:
                                div_df = load_dividends_from_parquet(
                                    self._benchmark_symbol, self._data._data_dir
                                )
                                if div_df is not None and not div_df.empty:
                                    div_df["timestamp"] = pd.to_datetime(div_df["timestamp"], utc=True)
                                    div_df = div_df[
                                        (div_df["timestamp"] >= start_ts)
                                        & (div_df["timestamp"] <= end_ts)
                                    ]
                                    if not div_df.empty:
                                        total_divs = float(div_df["dividend_per_share"].sum())
                                        dividend_yield = total_divs / initial_price
                            except Exception:
                                pass  # dividend data is optional

                            benchmark_return = price_return + dividend_yield
            except Exception as e:
                print(f"[Engine] Warning: Could not compute benchmark return for '{self._benchmark_symbol}': {e}")

        pending_orders = list(getattr(self._execution, "pending_orders", []))

        return compute_metrics(
            bar_history      = self._portfolio.bar_history,
            fill_history     = self._portfolio.history,
            initial_cash     = self._portfolio.initial_cash,
            dividend_income  = self._portfolio.total_dividend_income,
            trades           = self._portfolio.completed_trades,
            interval         = self._interval,
            benchmark_return = benchmark_return,
            total_commission_paid = self._portfolio.total_commission_paid,
            benchmark_closes = benchmark_closes,
            open_positions   = len(self._portfolio.open_positions),
            unrealized_pnl   = self._portfolio.unrealized_pnl,
            rejected_orders  = self._rejected_orders,
            partial_fills    = self._portfolio.partial_fill_count,
            dropped_signals  = self._dropped_signals,
            unfilled_orders  = len(pending_orders),
            skipped_symbols  = list(getattr(self._data, "skipped_symbols", [])),
            traded_notional  = self._portfolio.traded_notional,
        )

    # ------------------------------------------------------------------
    # Internal routing
    # ------------------------------------------------------------------

    def _route(self, event) -> None:
        """
        Dispatch a single event to its registered handler.

        Each handler may put new events onto self._queue, which will be
        processed in subsequent iterations of the drain loop.
        """
        if hasattr(event, "timestamp") and event.timestamp is None:
            event.timestamp = self._current_timestamp

        t = event.event_type

        if t == EventType.MARKET:
            self._strategy.on_market_event(event, self._queue)

        elif t == EventType.SIGNAL:
            outcome = self._orders.on_signal_event(event, self._queue)
            if outcome in DROPPED_OUTCOMES:
                # No order resulted (no cash, size rounded to zero, ...). Tell the
                # strategy to forget the signal so it can try again on the next bar,
                # instead of staying latched on a position that was never opened.
                self._dropped_signals += 1
                self._strategy.on_signal_dropped(event.symbol, event.signal_type)

        elif t == EventType.ORDER:
            self._execution.on_order_event(event, self._queue)

        elif t == EventType.FILL:
            self._handle_fill(event)

        elif t == EventType.DIVIDEND:
            self._portfolio.on_dividend_event(event)
            # Emit dividend event to frontend
            self._emit({
                "type":                "dividend",
                "symbol":              event.symbol,
                "dividend_per_share":  event.dividend_per_share,
                "timestamp":           event.timestamp.isoformat(),
            })

    def _handle_fill(self, event) -> None:
        """
        Apply a fill and report what really happened.

        Only fills the portfolio accepted are reported as trades, and with the
        quantity and price that were actually applied (after partial fills,
        slippage and commission). A rejected fill is reported as such, the order
        manager is told so it stops tracking the order, and the strategy is told to
        re-evaluate instead of staying latched on a position it never got.
        """
        result = self._portfolio.on_fill_event(event)
        self._orders.on_order_resolved(event.symbol, event.side, result.accepted)

        if result.accepted:
            self._emit_trade(result, event.timestamp)
            return

        self._rejected_orders += 1
        signal = SignalType.BUY if event.side == OrderSide.BUY else SignalType.SELL
        self._strategy.on_signal_dropped(event.symbol, signal)
        self._emit({
            "type":      "order_rejected",
            "symbol":    event.symbol,
            "side":      event.side.value,
            "quantity":  event.quantity,
            "reason":    result.reason,
            "timestamp": event.timestamp.isoformat(),
        })

    def _emit_trade(self, result: FillResult, timestamp, reason: Optional[str] = None) -> None:
        message = {
            "type":       "trade",
            "symbol":     result.symbol,
            "side":       result.side.value,
            "quantity":   result.quantity,
            "fill_price": round(result.price, 4),
            "timestamp":  timestamp.isoformat(),
            "commission": round(result.commission, 4),
            "partial":    result.partial,
        }
        if reason:
            message["reason"] = reason
        self._emit(message)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Engine("
            f"strategy={self._strategy!r}, "
            f"order_manager={self._orders!r})"
        )
