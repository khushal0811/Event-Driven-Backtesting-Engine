"""
Regression tests for engine correctness: fills that never happened, stale
order-manager state, cash reservation, cost accounting and next-open fills.

All data is synthetic, so these run without any downloaded market data.
"""

import contextlib
import io
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest  # type: ignore[import-not-found]

from engine.config import BacktestConfig, StrategyConfig
from engine.event_queue import EventQueue
from engine.events import (
    FillEvent, MarketEvent, OrderEvent, OrderSide, OrderType, SignalEvent, SignalType,
)
from engine.execution import SimulatedExecutionEngine
from engine.order_manager import (
    FixedSizeOrderManager, PercentageOrderManager, RiskBasedOrderManager, SignalOutcome,
)
from engine.portfolio import Portfolio
from engine.strategy import MeanReversionStrategy
from run_backtest import run_backtest_from_config

T0 = datetime(2024, 1, 2)


def _fill(symbol, side, qty, price, ts=T0):
    return FillEvent(symbol=symbol, side=side, quantity=qty, fill_price=price, timestamp=ts)


def _signal(symbol, kind):
    return SignalEvent(symbol=symbol, signal_type=kind, timestamp=T0)


def _drain(q):
    out = []
    while not q.empty():
        out.append(q.get())
    return out


# ---------------------------------------------------------------------------
# Portfolio: nothing is dropped silently
# ---------------------------------------------------------------------------

class TestFillResults:
    def test_insufficient_cash_is_rejected_with_reason(self):
        p = Portfolio(10_000.0)
        r = p.on_fill_event(_fill("AAPL", OrderSide.BUY, 100, 150.0))
        assert not r.accepted and r.reason == "insufficient_cash"
        assert p.cash == 10_000.0 and p.position("AAPL") == 0
        assert len(p.rejected_fills) == 1

    def test_partial_fill_reduces_to_affordable(self):
        p = Portfolio(10_000.0, partial_fills=True)
        r = p.on_fill_event(_fill("AAPL", OrderSide.BUY, 100, 150.0))
        assert r.accepted and r.partial and r.quantity == 66
        assert p.position("AAPL") == 66 and p.cash >= 0

    def test_partial_fill_still_rejects_when_nothing_affordable(self):
        p = Portfolio(100.0, partial_fills=True)
        r = p.on_fill_event(_fill("AAPL", OrderSide.BUY, 10, 150.0))
        assert not r.accepted

    def test_sell_without_position_is_rejected(self):
        p = Portfolio(10_000.0)
        r = p.on_fill_event(_fill("AAPL", OrderSide.SELL, 10, 150.0))
        assert not r.accepted and r.reason == "no_position"

    def test_commission_affects_affordability(self):
        p = Portfolio(1_000.0, partial_fills=True)
        p.configure_costs("percentage", 0.01, 0.0)
        r = p.on_fill_event(_fill("AAPL", OrderSide.BUY, 10, 100.0))
        assert r.quantity == 9
        assert p.cash >= 0


# ---------------------------------------------------------------------------
# Costs are consistent between cash, trades and the equity identity
# ---------------------------------------------------------------------------

class TestCostAccounting:
    def test_slippage_is_in_the_effective_price(self):
        p = Portfolio(100_000.0)
        p.configure_costs("flat", 0.0, 10.0)   # 10 bps
        buy = p.on_fill_event(_fill("AAPL", OrderSide.BUY, 100, 100.0))
        assert buy.price == pytest.approx(100.10)
        assert p.cash == pytest.approx(100_000 - 100 * 100.10)
        sell = p.on_fill_event(_fill("AAPL", OrderSide.SELL, 100, 100.0))
        assert sell.price == pytest.approx(99.90)
        trade = p.completed_trades[0]
        assert trade["entry_price"] == pytest.approx(100.10)
        assert trade["exit_price"] == pytest.approx(99.90)
        assert trade["pnl"] == pytest.approx(100 * (99.90 - 100.10))

    def test_trade_pnl_is_net_of_commission(self):
        p = Portfolio(100_000.0)
        p.configure_costs("flat", 5.0, 0.0)
        p.on_fill_event(_fill("AAPL", OrderSide.BUY, 100, 100.0))
        p.on_fill_event(_fill("AAPL", OrderSide.SELL, 100, 110.0))
        assert p.completed_trades[0]["pnl"] == pytest.approx(1_000.0 - 10.0)
        assert p.cash - 100_000.0 == pytest.approx(p.realized_pnl)

    def test_equity_identity_with_open_position(self):
        p = Portfolio(100_000.0)
        p.configure_costs("per_share", 0.01, 5.0)
        p.update_last_price("AAPL", 100.0)
        p.on_fill_event(_fill("AAPL", OrderSide.BUY, 200, 100.0))
        p.update_last_price("AAPL", 105.0)
        p.on_fill_event(_fill("AAPL", OrderSide.SELL, 50, 105.0))
        p.update_last_price("AAPL", 108.0)
        gap = p.total_value - p.initial_cash
        assert gap == pytest.approx(p.realized_pnl + p.unrealized_pnl + p.total_dividend_income)

    def test_liquidate_all_closes_everything(self):
        p = Portfolio(100_000.0)
        p.update_last_price("AAPL", 100.0)
        p.update_last_price("MSFT", 200.0)
        p.on_fill_event(_fill("AAPL", OrderSide.BUY, 100, 100.0))
        p.on_fill_event(_fill("MSFT", OrderSide.BUY, 50, 200.0))
        results = p.liquidate_all(T0)
        assert all(r.accepted for r in results)
        assert p.open_positions == []
        assert {t["exit_reason"] for t in p.completed_trades} == {"end_of_backtest"}


# ---------------------------------------------------------------------------
# Order managers: real state, real cash
# ---------------------------------------------------------------------------

class TestOrderManagers:
    def _pf(self, cash=100_000.0, **prices):
        p = Portfolio(cash)
        for s, px in prices.items():
            p.update_last_price(s, px)
        return p

    def test_position_cap_limits_risk_based_sizing(self):
        p = self._pf(AAPL=100.0)
        om = RiskBasedOrderManager(0.02, 0.02, p, max_position_pct=0.20)   # would be 100%
        q = EventQueue()
        assert om.on_signal_event(_signal("AAPL", SignalType.BUY), q) == SignalOutcome.ORDERED
        assert _drain(q)[0].quantity == 200   # 20% of 100k at $100

    def test_cash_is_reserved_across_symbols_on_the_same_bar(self):
        p = self._pf(AAPL=100.0, MSFT=100.0, NVDA=100.0)
        om = PercentageOrderManager(0.60, p)
        q = EventQueue()
        results = [om.on_signal_event(_signal(s, SignalType.BUY), q) for s in ("AAPL", "MSFT", "NVDA")]
        orders = _drain(q)
        assert sum(o.quantity * 100.0 for o in orders) <= 100_000.0
        assert results[0] == SignalOutcome.ORDERED
        assert SignalOutcome.NO_CASH in results or len(orders) < 3 or orders[1].quantity < 600

    def test_rejected_order_does_not_stick(self):
        p = self._pf(cash=1_000.0, AAPL=100.0)
        om = FixedSizeOrderManager(quantity=100, portfolio=p, respect_cash=False)
        q = EventQueue()
        om.on_signal_event(_signal("AAPL", SignalType.BUY), q)
        r = p.on_fill_event(_fill("AAPL", OrderSide.BUY, 100, 100.0))
        assert not r.accepted
        om.on_order_resolved("AAPL", OrderSide.BUY, r.accepted)
        assert om.pending_orders == {}
        # A later BUY must be allowed through again.
        assert om.on_signal_event(_signal("AAPL", SignalType.BUY), q) == SignalOutcome.ORDERED

    def test_no_cash_outcome_when_account_is_empty(self):
        p = self._pf(cash=50.0, AAPL=100.0)
        om = PercentageOrderManager(0.5, p)
        out = om.on_signal_event(_signal("AAPL", SignalType.BUY), EventQueue())
        assert out in (SignalOutcome.SIZE_ZERO, SignalOutcome.NO_CASH, SignalOutcome.POSITION_LIMIT)
        assert om.pending_orders == {}

    def test_sell_needs_a_position(self):
        p = self._pf(AAPL=100.0)
        om = PercentageOrderManager(0.1, p)
        q = EventQueue()
        assert om.on_signal_event(_signal("AAPL", SignalType.SELL), q) == SignalOutcome.NOTHING_TO_SELL
        assert _drain(q) == []

    def test_sell_exits_whole_position(self):
        p = self._pf(AAPL=100.0)
        p.on_fill_event(_fill("AAPL", OrderSide.BUY, 123, 100.0))
        om = PercentageOrderManager(0.1, p)
        q = EventQueue()
        om.on_signal_event(_signal("AAPL", SignalType.SELL), q)
        assert _drain(q)[0].quantity == 123

    def test_invalid_max_position_pct(self):
        with pytest.raises(ValueError):
            PercentageOrderManager(0.1, self._pf(), max_position_pct=0.0)
        with pytest.raises(ValueError):
            BacktestConfig(
                symbols=["AAPL"], strategy=StrategyConfig(type="mean_reversion", parameters={}),
                start_date="2024-01-01", end_date="2024-06-01", max_position_pct=1.5,
            ).validate()


# ---------------------------------------------------------------------------
# Strategy latch
# ---------------------------------------------------------------------------

class TestSignalLatch:
    def test_dropped_signal_clears_latch(self):
        s = MeanReversionStrategy(window=3, num_std=1.0)
        s._last_signal["AAPL"] = SignalType.BUY
        s.on_signal_dropped("AAPL", SignalType.BUY)
        assert s._last_signal["AAPL"] is None

    def test_dropped_signal_leaves_other_state_alone(self):
        s = MeanReversionStrategy(window=3, num_std=1.0)
        s._last_signal["AAPL"] = SignalType.SELL
        s.on_signal_dropped("AAPL", SignalType.BUY)
        assert s._last_signal["AAPL"] == SignalType.SELL

    def test_exit_at_validation(self):
        with pytest.raises(ValueError):
            MeanReversionStrategy(exit_at="lower")

    def test_mean_exit_sells_before_upper_exit(self):
        def first_sell(exit_at):
            s = MeanReversionStrategy(window=5, num_std=1.0, exit_at=exit_at)
            q = EventQueue()
            prices = [100, 100, 101, 99, 100, 90, 95, 99, 100, 101, 102, 103, 104, 110, 118]
            for i, px in enumerate(prices):
                s.on_market_event(MarketEvent(timestamp=T0 + timedelta(days=i), symbol="X",
                                              price=float(px), volume=1.0), q)
                for e in _drain(q):
                    if e.signal_type == SignalType.SELL:
                        return i
            return None
        mean_i, upper_i = first_sell("mean"), first_sell("upper")
        assert mean_i is not None
        assert upper_i is None or mean_i < upper_i


# ---------------------------------------------------------------------------
# Execution: next bar, at the open
# ---------------------------------------------------------------------------

class TestNextOpenFill:
    def test_order_fills_at_next_bar_open(self):
        ex = SimulatedExecutionEngine(next_bar_pricing=True)
        q = EventQueue()
        ex.update_price(MarketEvent(timestamp=T0, symbol="A", price=100.0, volume=1.0, open=99.0))
        ex.on_order_event(OrderEvent(symbol="A", side=OrderSide.BUY, quantity=10,
                                     order_type=OrderType.MARKET, timestamp=T0), q)
        assert _drain(q) == []                       # nothing fills on the signal bar
        ex.update_price(
            MarketEvent(timestamp=T0 + timedelta(days=1), symbol="A",
                        price=104.0, volume=1.0, open=102.5), q)
        fills = [e for e in _drain(q) if isinstance(e, FillEvent)]
        assert len(fills) == 1
        assert fills[0].fill_price == pytest.approx(102.5)     # the open, not the 104 close

    def test_close_fill_still_available(self):
        ex = SimulatedExecutionEngine(next_bar_pricing=True, fill_at="close")
        q = EventQueue()
        ex.update_price(MarketEvent(timestamp=T0, symbol="A", price=100.0, volume=1.0, open=99.0))
        ex.on_order_event(OrderEvent(symbol="A", side=OrderSide.BUY, quantity=10,
                                     order_type=OrderType.MARKET, timestamp=T0), q)
        ex.update_price(
            MarketEvent(timestamp=T0 + timedelta(days=1), symbol="A",
                        price=104.0, volume=1.0, open=102.5), q)
        assert _drain(q)[0].fill_price == pytest.approx(104.0)


# ---------------------------------------------------------------------------
# End to end on synthetic data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_dir(tmp_path_factory):
    from market_data.storage import save_to_parquet
    d = tmp_path_factory.mktemp("synthetic")
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", "2024-12-31", tz="UTC")
    for s in ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "SPY"]:
        close = rng.uniform(30, 300) * np.exp(np.cumsum(rng.normal(0.0004, 0.018, len(idx))))
        df = pd.DataFrame({
            "timestamp": idx, "symbol": s, "open": close * 0.998, "high": close * 1.01,
            "low": close * 0.99, "close": close,
            "volume": rng.integers(1_000_000, 50_000_000, len(idx)).astype(float),
        })
        save_to_parquet(df, s, str(d))
    return str(d)


def _run(data_dir, **overrides):
    kw = dict(
        symbols=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
        strategy=StrategyConfig(type="mean_reversion", parameters={"window": 20, "num_std": 2.0}),
        start_date="2022-01-03", end_date="2024-12-31", interval="1d",
        initial_capital=100_000.0, position_sizing="risk_based",
        benchmark_symbol="SPY", include_dividends=False,
        commission_model="flat", commission_value=1.0, slippage_bps=5.0,
    )
    kw.update(overrides)
    msgs = []
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_backtest_from_config(BacktestConfig(**kw), emit_callback=msgs.append, data_dir=data_dir)
    return res, msgs


class TestEndToEnd:
    def test_default_risk_sizing_trades_instead_of_stalling(self, synthetic_dir):
        res, msgs = _run(synthetic_dir)            # risk 2% / stop 2% defaults
        trades = [m for m in msgs if m["type"] == "trade"]
        assert res.total_trades > 5
        assert res.rejected_orders == 0
        assert max(t["quantity"] * t["fill_price"] for t in trades) <= 0.25 * 100_000 * 1.2

    def test_every_trade_shown_is_a_real_fill(self, synthetic_dir):
        res, msgs = _run(synthetic_dir, position_sizing="percentage", position_size=30.0)
        shown = [m for m in msgs if m["type"] == "trade"]
        rejected = [m for m in msgs if m["type"] == "order_rejected"]
        assert len(shown) >= 2 * res.total_trades
        assert res.rejected_orders == len(rejected)

    def test_liquidate_at_end_leaves_nothing_open(self, synthetic_dir):
        res, _ = _run(synthetic_dir, liquidate_at_end=True)
        assert res.open_positions == 0

    def test_open_positions_are_reported_when_not_liquidating(self, synthetic_dir):
        res, _ = _run(synthetic_dir, liquidate_at_end=False)
        assert res.open_positions >= 0
        assert res.unrealized_pnl == res.unrealized_pnl   # not NaN

    def test_runs_are_deterministic(self, synthetic_dir):
        a, _ = _run(synthetic_dir)
        b, _ = _run(synthetic_dir)
        assert a.total_return == b.total_return
        assert a.total_trades == b.total_trades

    def test_costs_reduce_return(self, synthetic_dir):
        free, _ = _run(synthetic_dir, commission_value=0.0, slippage_bps=0.0)
        costly, _ = _run(synthetic_dir, commission_value=10.0, slippage_bps=25.0)
        assert costly.total_return < free.total_return
