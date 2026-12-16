"""
order_manager.py — Order Management layer for the backtesting engine.

Defines:
  - SignalOutcome            : What happened to a signal (ordered, or why not).
  - OrderManager             : Abstract base class all order managers implement.
  - FixedSizeOrderManager    : Fixed-quantity market orders.
  - PercentageOrderManager   : Percentage-of-equity position sizing.
  - RiskBasedOrderManager    : Risk-per-trade position sizing.

Contract:
  - Receives SignalEvents from the engine loop and pushes OrderEvents onto the
    shared EventQueue.
  - Long-only: a SELL needs a held position, and a SELL exits the whole position
    (Percentage and RiskBased) so no residual shares are ever left behind.
  - The state it relies on is the Portfolio's real position plus the orders it has
    in flight. It never trusts a remembered "I think we are long" flag, because that
    drifts out of sync the moment a fill is reduced or rejected.
  - Every BUY is sized against real constraints: the sizing model, a per-position
    cap (max_position_pct), and the cash that is actually free after the orders
    already queued on the same bar. Ten signals on one bar can no longer each claim
    the whole account.
  - Every signal returns a SignalOutcome, so the engine can tell the strategy when
    a signal did not turn into an order and it should try again on the next bar.
  - Fully deterministic: same signals and same portfolio state give the same orders.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from engine.portfolio import Portfolio

from engine.events import (
    SignalEvent,
    OrderEvent,
    OrderSide,
    OrderType,
    SignalType,
)
from engine.event_queue import EventQueue


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------

class SignalOutcome(str, Enum):
    """What happened to a signal."""
    ORDERED          = "ordered"            # an order was queued
    DUPLICATE        = "duplicate"          # already positioned / order already in flight
    NOTHING_TO_SELL  = "nothing_to_sell"    # long-only: no position to exit
    NO_PRICE         = "no_price"           # no market price seen yet
    SIZE_ZERO        = "size_zero"          # the sizing model rounded down to nothing
    NO_CASH          = "no_cash"            # not enough free cash for even one share
    POSITION_LIMIT   = "position_limit"     # max_position_pct leaves no room
    ORDER_IN_FLIGHT  = "order_in_flight"    # an opposite order is still waiting to fill


# Outcomes where the strategy should be told to forget the signal and try again on
# the next bar. DUPLICATE and NOTHING_TO_SELL are deliberately not here: the
# strategy's state is already correct for those.
DROPPED_OUTCOMES = frozenset({
    SignalOutcome.NO_PRICE,
    SignalOutcome.SIZE_ZERO,
    SignalOutcome.NO_CASH,
    SignalOutcome.POSITION_LIMIT,
    SignalOutcome.ORDER_IN_FLIGHT,
})


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class OrderManager(ABC):
    """All order managers implement this interface."""

    @abstractmethod
    def on_signal_event(self, event: SignalEvent, queue: EventQueue) -> Optional[SignalOutcome]:
        """Convert a SignalEvent into an OrderEvent (if allowed) and enqueue it."""
        ...

    def on_order_resolved(self, symbol: str, side: OrderSide, accepted: bool) -> None:
        """
        Called by the engine when an order has been filled or rejected, so the
        manager can stop tracking it. Default: nothing to track.
        """
        return None


# ---------------------------------------------------------------------------
# Shared implementation
# ---------------------------------------------------------------------------

class _SizedOrderManager(OrderManager):
    """
    Common signal handling. Subclasses only decide how many shares the sizing
    model wants (`_target_quantity`) and how many to sell on an exit.

    Args:
        portfolio        : The Portfolio, for positions, cash, prices and equity.
        max_position_pct : Most equity one position may use, in (0, 1].
        cash_buffer      : Extra headroom reserved on every BUY, as a fraction.
                           Orders fill at the next bar, which can open above the
                           price the order was sized at, and commission and
                           slippage cost extra. Default 0 (run_backtest_from_config uses 1%).
        respect_cash     : If False, skip the cash and reservation checks and let
                           the Portfolio decide. Only for unit tests.
    """

    def __init__(
        self,
        portfolio:        Optional["Portfolio"],
        max_position_pct: float = 1.0,
        cash_buffer:      float = 0.0,
        respect_cash:     bool  = True,
    ) -> None:
        if not (0 < max_position_pct <= 1.0):
            raise ValueError(f"max_position_pct must be in (0, 1], got {max_position_pct}.")
        if cash_buffer < 0:
            raise ValueError(f"cash_buffer must be >= 0, got {cash_buffer}.")
        self._portfolio        = portfolio
        self._max_position_pct = max_position_pct
        self._cash_buffer      = cash_buffer
        self._respect_cash     = respect_cash
        # symbol -> (side, cash reserved). Orders queued but not yet filled.
        self._pending: Dict[str, Tuple[OrderSide, float]] = {}

    # -- sizing hooks ----------------------------------------------------

    @abstractmethod
    def _target_quantity(self, price: float) -> int:
        """Shares the sizing model wants for a new position at `price`."""
        ...

    def _exit_quantity(self, held: int) -> int:
        """Shares to sell on an exit. Default: the whole position."""
        return held

    # -- signal handling -------------------------------------------------

    def on_signal_event(self, event: SignalEvent, queue: EventQueue) -> SignalOutcome:
        symbol = event.symbol
        side   = OrderSide.BUY if event.signal_type == SignalType.BUY else OrderSide.SELL
        pf     = self._portfolio
        assert pf is not None, "a portfolio is required"

        held    = pf.position(symbol)
        pending = self._pending.get(symbol)

        # Self-heal: a pending order the portfolio has already acted on is stale
        # (a BUY that now shows as held, a SELL that now shows as flat).
        if pending is not None and (
            (pending[0] == OrderSide.BUY and held > 0)
            or (pending[0] == OrderSide.SELL and held <= 0)
        ):
            del self._pending[symbol]
            pending = None

        if pending is not None:
            return SignalOutcome.DUPLICATE if pending[0] == side else SignalOutcome.ORDER_IN_FLIGHT

        if side == OrderSide.BUY and held > 0:
            return SignalOutcome.DUPLICATE
        if side == OrderSide.SELL and held <= 0:
            return SignalOutcome.NOTHING_TO_SELL

        price = pf.last_price(symbol)
        if not price or price <= 0:
            return SignalOutcome.NO_PRICE

        reserved = 0.0
        if side == OrderSide.SELL:
            quantity = self._exit_quantity(held)
            if quantity <= 0:
                return SignalOutcome.SIZE_ZERO
        else:
            quantity, outcome = self._buy_quantity(price)
            if quantity <= 0:
                return outcome
            reserved = quantity * price * (1.0 + self._cash_buffer)

        queue.put(OrderEvent(
            symbol     = symbol,
            side       = side,
            quantity   = quantity,
            order_type = OrderType.MARKET,
            timestamp  = event.timestamp,
        ))
        self._pending[symbol] = (side, reserved)
        return SignalOutcome.ORDERED

    def _buy_quantity(self, price: float) -> Tuple[int, SignalOutcome]:
        pf = self._portfolio
        assert pf is not None

        quantity = self._target_quantity(price)
        if quantity <= 0:
            return 0, SignalOutcome.SIZE_ZERO

        # Per-position cap.
        cap = int((pf.total_value * self._max_position_pct) / price)
        if cap < quantity:
            quantity = cap
        if quantity <= 0:
            return 0, SignalOutcome.POSITION_LIMIT

        # Cash that is really free: cash minus what the orders already queued on
        # this bar (or still waiting to fill) have claimed.
        if self._respect_cash:
            reserved = sum(r for _, r in self._pending.values())
            budget   = (pf.cash - reserved) / (1.0 + self._cash_buffer)
            affordable = int(budget / price) if budget > 0 else 0
            if affordable < quantity:
                quantity = affordable
            if quantity <= 0:
                return 0, SignalOutcome.NO_CASH

        return quantity, SignalOutcome.ORDERED

    def on_order_resolved(self, symbol: str, side: OrderSide, accepted: bool) -> None:
        pending = self._pending.get(symbol)
        if pending is not None and pending[0] == side:
            del self._pending[symbol]

    @property
    def pending_orders(self) -> Dict[str, OrderSide]:
        """Orders queued but not yet filled, by symbol."""
        return {s: side for s, (side, _) in self._pending.items()}


# ---------------------------------------------------------------------------
# Fixed-size
# ---------------------------------------------------------------------------

class FixedSizeOrderManager(_SizedOrderManager):
    """
    Translates every signal into a fixed-quantity market order.

      - Each BUY  order is for exactly `quantity` units (less if cash or
        max_position_pct does not allow it).
      - Each SELL order is for `quantity` units, or the whole position if smaller.
      - A signal in the direction already held is ignored.

    If no portfolio is supplied the manager falls back to the original behaviour:
    it remembers the last BUY it sent, and never sells.

    Args:
        quantity  : Number of units per order. Must be a positive integer.
        portfolio : The Portfolio. Optional, see above.

    Raises:
        ValueError: If quantity <= 0.
    """

    def __init__(
        self,
        quantity:         int = 100,
        portfolio:        Optional["Portfolio"] = None,
        max_position_pct: float = 1.0,
        cash_buffer:      float = 0.0,
        respect_cash:     bool  = True,
    ) -> None:
        if quantity <= 0:
            raise ValueError(f"quantity must be a positive integer, got {quantity}.")
        super().__init__(portfolio, max_position_pct, cash_buffer, respect_cash)
        self._quantity = quantity
        self._belief: Dict[str, Optional[SignalType]] = {}

    def _target_quantity(self, price: float) -> int:
        return self._quantity

    def _exit_quantity(self, held: int) -> int:
        return min(self._quantity, held)

    def on_signal_event(self, event: SignalEvent, queue: EventQueue) -> SignalOutcome:
        if self._portfolio is not None:
            return super().on_signal_event(event, queue)

        # No portfolio: original, belief-based behaviour. It can only open positions.
        if event.signal_type == SignalType.SELL:
            return SignalOutcome.NOTHING_TO_SELL
        if self._belief.get(event.symbol) == SignalType.BUY:
            return SignalOutcome.DUPLICATE
        queue.put(OrderEvent(
            symbol     = event.symbol,
            side       = OrderSide.BUY,
            quantity   = self._quantity,
            order_type = OrderType.MARKET,
            timestamp  = event.timestamp,
        ))
        self._belief[event.symbol] = SignalType.BUY
        return SignalOutcome.ORDERED

    @property
    def quantity(self) -> int:
        """Fixed order size in units."""
        return self._quantity

    def open_position(self, symbol: str) -> Optional[SignalType]:
        """Direction currently held for a symbol, or None."""
        if self._portfolio is not None:
            return SignalType.BUY if self._portfolio.position(symbol) > 0 else None
        return self._belief.get(symbol)

    def __repr__(self) -> str:
        return f"FixedSizeOrderManager(quantity={self._quantity})"


# ---------------------------------------------------------------------------
# Percentage-of-equity
# ---------------------------------------------------------------------------

class PercentageOrderManager(_SizedOrderManager):
    """
    Sizes each BUY as a fixed percentage of current portfolio equity.

    Example: 10% allocation, $100k portfolio, AAPL at $150
    -> quantity = floor((100,000 x 0.10) / 150) = 66 shares

    Args:
        percent_of_equity : Fraction of equity per position, in (0, 1].
        portfolio         : The Portfolio.

    Raises:
        ValueError: If percent_of_equity is not in (0, 1].
    """

    def __init__(
        self,
        percent_of_equity: float,
        portfolio:         "Portfolio",
        max_position_pct:  float = 1.0,
        cash_buffer:       float = 0.0,
        respect_cash:      bool  = True,
    ) -> None:
        if not (0 < percent_of_equity <= 1.0):
            raise ValueError(
                f"percent_of_equity must be in (0, 1], got {percent_of_equity}."
            )
        super().__init__(portfolio, max_position_pct, cash_buffer, respect_cash)
        self._pct = percent_of_equity

    def _target_quantity(self, price: float) -> int:
        assert self._portfolio is not None
        return int((self._portfolio.total_value * self._pct) / price)

    def __repr__(self) -> str:
        return f"PercentageOrderManager(percent={self._pct:.1%})"


# ---------------------------------------------------------------------------
# Risk-based
# ---------------------------------------------------------------------------

class RiskBasedOrderManager(_SizedOrderManager):
    """
    Sizes each BUY so the amount at risk equals a fixed share of equity.

        quantity = floor((equity x risk_per_trade) / (price x stop_fraction))

    The stop distance is a fixed fraction of price. Note what that formula implies:
    risk 2% with a 2% stop is a position worth 100% of equity. That is the formula
    working as written, which is why `max_position_pct` exists: it caps the position
    so the model cannot commit the whole account to one name.

    Args:
        risk_per_trade   : Fraction of equity to risk per trade, in (0, 0.20].
        stop_fraction    : Stop distance as a fraction of price, in (0, 0.50].
        portfolio        : The Portfolio.
        max_position_pct : Most equity one position may use, in (0, 1].

    Raises:
        ValueError: If risk_per_trade or stop_fraction are out of range.
    """

    def __init__(
        self,
        risk_per_trade:   float,
        stop_fraction:    float,
        portfolio:        "Portfolio",
        max_position_pct: float = 1.0,
        cash_buffer:      float = 0.0,
        respect_cash:     bool  = True,
    ) -> None:
        if not (0 < risk_per_trade <= 0.20):
            raise ValueError(
                f"risk_per_trade must be in (0, 0.20], got {risk_per_trade}."
            )
        if not (0 < stop_fraction <= 0.50):
            raise ValueError(
                f"stop_fraction must be in (0, 0.50], got {stop_fraction}."
            )
        super().__init__(portfolio, max_position_pct, cash_buffer, respect_cash)
        self._risk          = risk_per_trade
        self._stop_fraction = stop_fraction

    def _target_quantity(self, price: float) -> int:
        assert self._portfolio is not None
        risk_amount = self._portfolio.total_value * self._risk
        stop_dist   = price * self._stop_fraction
        return int(risk_amount / stop_dist)

    def __repr__(self) -> str:
        return (
            f"RiskBasedOrderManager("
            f"risk={self._risk:.1%}, stop={self._stop_fraction:.1%}, "
            f"max_position={self._max_position_pct:.0%})"
        )
