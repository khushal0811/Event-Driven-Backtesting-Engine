"""
portfolio.py — Portfolio accounting for the backtesting engine.

Tracks:
  - Cash balance (updated on every accepted fill)
  - Positions per symbol (long-only, net quantity >= 0)
  - Cost-basis lots per symbol (FIFO), carrying the commission paid on entry
  - Holdings value (positions x last market price)
  - Equity curve snapshots (per fill and per bar)
  - Completed round-trip trades, with commission and slippage already included

The Portfolio is the single source of truth for P&L state. No other module
modifies cash or positions.

Every fill returns a FillResult. A fill is never dropped silently: it is either
accepted (possibly reduced to a partial fill) or rejected with a reason, and the
engine uses that result to decide what to tell the strategy, the order manager and
the UI.

Accounting identity (checked by the test suite):

    final_equity - initial_cash
        == realized_pnl + unrealized_pnl + dividend_income

where realized and unrealized P&L are both net of entry/exit commission and
slippage.

Usage (engine loop):
    portfolio.update_last_price(symbol, price)    # on every MarketEvent
    result = portfolio.on_fill_event(fill_event)  # on every FillEvent
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

from engine.events import DividendEvent, FillEvent, MarketEvent, OrderSide


# ---------------------------------------------------------------------------
# Snapshot — one row of the equity curve
# ---------------------------------------------------------------------------

@dataclass
class PortfolioSnapshot:
    """Immutable record of portfolio state at a point in time."""
    timestamp:      datetime
    cash:           float
    holdings_value: float
    total_value:    float


# ---------------------------------------------------------------------------
# Fill result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FillResult:
    """
    What actually happened to a fill.

    Attributes:
        accepted           : True if any quantity was filled.
        symbol, side       : The order's symbol and side.
        requested_quantity : What the order asked for.
        quantity           : What was actually filled (0 when rejected).
        price              : Effective fill price, slippage included.
        commission         : Commission charged on this fill.
        reason             : Why the fill was rejected, or why it was reduced.
        partial            : True if the filled quantity is less than requested.
    """
    accepted:           bool
    symbol:             str
    side:               OrderSide
    requested_quantity: int
    quantity:           int
    price:              float
    commission:         float
    reason:             Optional[str] = None
    partial:            bool = False


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

class Portfolio:
    """
    Maintains cash, positions, cost-basis lots, and a running equity curve.

    Args:
        initial_cash  : Starting capital in dollars. Must be positive.
        partial_fills : If True, a BUY that costs more than the available cash is
                        reduced to what can be afforded instead of being rejected.
                        This covers gaps between the price an order was sized at and
                        the price it fills at. Defaults to False.

    Raises:
        ValueError: If initial_cash <= 0.
    """

    def __init__(self, initial_cash: float = 100_000.0, partial_fills: bool = False) -> None:
        if initial_cash <= 0:
            raise ValueError(
                f"initial_cash must be positive, got {initial_cash}."
            )

        self._cash:         float = initial_cash
        self._initial_cash: float = initial_cash
        self._partial_fills: bool = partial_fills

        # Net quantity per symbol (long-only: always >= 0)
        self._positions: Dict[str, int] = {}

        # Last known market price per symbol
        self._prices: Dict[str, float] = {}

        # FIFO cost-basis lots per symbol. Each lot:
        #   {"price": effective entry price, "qty": remaining shares,
        #    "comm_ps": entry commission per share, "timestamp": entry time}
        self._lots: Dict[str, List[dict]] = {}

        # Equity curve — one snapshot per accepted fill
        self._fill_history: List[PortfolioSnapshot] = []

        # Continuous equity curve — one snapshot per market bar
        self._bar_history: List[PortfolioSnapshot] = []

        self._total_dividend_income: float = 0.0
        self._completed_trades: List[dict] = []
        self._rejected_fills: List[FillResult] = []
        self._partial_fill_count: int = 0
        self._traded_notional: float = 0.0

        self._total_commission_paid: float = 0.0
        self._commission_model: str   = "flat"
        self._commission_value: float = 0.0
        self._slippage_bps:     float = 0.0

    # ------------------------------------------------------------------
    # Cost model
    # ------------------------------------------------------------------

    def configure_costs(
        self,
        commission_model: str,
        commission_value: float,
        slippage_bps:     float,
    ) -> None:
        self._commission_model = commission_model
        self._commission_value = commission_value
        self._slippage_bps     = slippage_bps

    def _calculate_commission(self, qty: int, price: float) -> float:
        if qty <= 0:
            return 0.0
        notional = qty * price
        if self._commission_model == "flat":
            return self._commission_value
        if self._commission_model == "per_share":
            return qty * self._commission_value
        if self._commission_model == "percentage":
            return notional * self._commission_value
        return 0.0

    def _buy_cost(self, qty: int, unit_price: float) -> float:
        return qty * unit_price + self._calculate_commission(qty, unit_price)

    def _max_affordable(self, unit_price: float) -> int:
        """Largest quantity whose total cost (commission included) fits in cash."""
        if unit_price <= 0 or self._cash <= 0:
            return 0
        if self._commission_model == "flat":
            budget = self._cash - self._commission_value
            q = int(budget // unit_price) if budget > 0 else 0
        elif self._commission_model == "per_share":
            q = int(self._cash // (unit_price + self._commission_value))
        elif self._commission_model == "percentage":
            q = int(self._cash // (unit_price * (1.0 + self._commission_value)))
        else:
            q = int(self._cash // unit_price)
        # Guard against floating point error in the closed forms above.
        while q > 0 and self._buy_cost(q, unit_price) > self._cash + 1e-9:
            q -= 1
        return max(q, 0)

    # ------------------------------------------------------------------
    # Engine loop hooks
    # ------------------------------------------------------------------

    def update_market_value(self, event: MarketEvent) -> None:
        """Record the latest price for a symbol and snapshot equity."""
        self._prices[event.symbol] = event.price
        self._bar_history.append(self._snapshot(event.timestamp))

    def update_last_price(self, symbol: str, price: float) -> None:
        """Update last known price without creating a snapshot."""
        self._prices[symbol] = price

    def record_bar_snapshot(self, timestamp: datetime) -> None:
        """Record an equity snapshot (usually once per consolidated bar)."""
        self._bar_history.append(self._snapshot(timestamp))

    def _snapshot(self, timestamp: datetime) -> PortfolioSnapshot:
        return PortfolioSnapshot(
            timestamp      = timestamp,
            cash           = self._cash,
            holdings_value = self.holdings_value,
            total_value    = self.total_value,
        )

    def on_fill_event(self, event: FillEvent, reason: Optional[str] = None) -> FillResult:
        """
        Apply a fill to cash, positions and cost-basis lots.

        BUY  -> cash decreases, a new lot is opened
        SELL -> cash increases, lots are closed FIFO and round trips recorded

        Args:
            event  : The fill to apply.
            reason : Optional exit reason recorded on any trade this fill closes
                     (for example "end_of_backtest"). Defaults to "signal".

        Returns:
            A FillResult describing exactly what happened.
        """
        if event.side == OrderSide.BUY:
            result = self._apply_buy(event)
        else:
            result = self._apply_sell(event, reason or "signal")

        if result.accepted:
            self._fill_history.append(self._snapshot(event.timestamp))
            self._traded_notional += result.quantity * result.price
            if result.partial:
                self._partial_fill_count += 1
        else:
            self._rejected_fills.append(result)
        return result

    # ------------------------------------------------------------------
    # Fill application
    # ------------------------------------------------------------------

    def _reject(self, event: FillEvent, price: float, why: str) -> FillResult:
        return FillResult(
            accepted=False, symbol=event.symbol, side=event.side,
            requested_quantity=event.quantity, quantity=0,
            price=price, commission=0.0, reason=why,
        )

    def _apply_buy(self, event: FillEvent) -> FillResult:
        symbol    = event.symbol
        requested = event.quantity
        unit      = event.fill_price * (1.0 + self._slippage_bps / 10_000.0)

        if requested <= 0 or unit <= 0:
            return self._reject(event, unit, "zero_quantity")

        if self._buy_cost(requested, unit) <= self._cash + 1e-9:
            qty = requested
        elif self._partial_fills:
            qty = min(requested, self._max_affordable(unit))
            if qty <= 0:
                return self._reject(event, unit, "insufficient_cash")
        else:
            return self._reject(event, unit, "insufficient_cash")

        commission = self._calculate_commission(qty, unit)
        self._cash -= qty * unit + commission
        self._total_commission_paid += commission
        self._positions[symbol] = self._positions.get(symbol, 0) + qty
        self._lots.setdefault(symbol, []).append({
            "price":     unit,
            "qty":       qty,
            "comm_ps":   commission / qty,
            "timestamp": event.timestamp,
        })

        partial = qty < requested
        return FillResult(
            accepted=True, symbol=symbol, side=OrderSide.BUY,
            requested_quantity=requested, quantity=qty, price=unit,
            commission=commission,
            reason="reduced_to_available_cash" if partial else None,
            partial=partial,
        )

    def _apply_sell(self, event: FillEvent, exit_reason: str) -> FillResult:
        symbol    = event.symbol
        requested = event.quantity
        held      = self._positions.get(symbol, 0)
        unit      = event.fill_price * (1.0 - self._slippage_bps / 10_000.0)

        if held <= 0:
            return self._reject(event, unit, "no_position")
        if requested <= 0 or unit <= 0:
            return self._reject(event, unit, "zero_quantity")

        qty        = min(requested, held)
        commission = self._calculate_commission(qty, unit)
        self._cash += qty * unit - commission
        self._total_commission_paid += commission
        self._positions[symbol] = held - qty

        # Close lots FIFO. Entry commission is carried per share on each lot and the
        # exit commission is spread evenly over the shares sold, so a trade's P&L is
        # exactly what it cost in cash.
        exit_comm_ps = commission / qty
        remaining    = qty
        lots         = self._lots.get(symbol, [])
        while remaining > 0 and lots:
            lot       = lots[0]
            close_qty = min(remaining, lot["qty"])
            basis     = close_qty * (lot["price"] + lot["comm_ps"])
            pnl       = close_qty * (unit - lot["price"] - lot["comm_ps"] - exit_comm_ps)
            held_for  = (event.timestamp - lot["timestamp"]).total_seconds() / 86_400.0
            self._completed_trades.append({
                "symbol":       symbol,
                "pnl":          pnl,
                "return":       pnl / basis if basis > 0 else 0.0,
                "qty":          close_qty,
                "entry_price":  lot["price"],
                "exit_price":   unit,
                "entry_time":   lot["timestamp"],
                "exit_time":    event.timestamp,
                "commission":   close_qty * (lot["comm_ps"] + exit_comm_ps),
                "holding_days": held_for,
                "exit_reason":  exit_reason,
                "direction":    "long",
            })
            remaining   -= close_qty
            lot["qty"]  -= close_qty
            if lot["qty"] <= 0:
                lots.pop(0)
        if not lots:
            self._lots.pop(symbol, None)

        partial = qty < requested
        return FillResult(
            accepted=True, symbol=symbol, side=OrderSide.SELL,
            requested_quantity=requested, quantity=qty, price=unit,
            commission=commission,
            reason="capped_to_position" if partial else None,
            partial=partial,
        )

    def liquidate_all(self, timestamp: datetime) -> List[FillResult]:
        """
        Sell every open position at its last known price.

        Used for the optional end-of-backtest close-out, so every buy becomes a
        completed round trip. Costs and slippage apply like any other sell.
        """
        results: List[FillResult] = []
        for symbol in sorted(self._positions):
            qty   = self._positions.get(symbol, 0)
            price = self._prices.get(symbol)
            if qty <= 0 or price is None:
                continue
            fill = FillEvent(
                symbol=symbol, side=OrderSide.SELL, quantity=qty,
                fill_price=price, timestamp=timestamp,
            )
            results.append(self.on_fill_event(fill, reason="end_of_backtest"))
        return results

    def on_dividend_event(self, event: "DividendEvent") -> None:
        """Credit dividend cash for long positions held on the ex-date."""
        qty = self._positions.get(event.symbol, 0)
        if qty <= 0:
            return
        adjustment = qty * event.dividend_per_share
        self._cash += adjustment
        self._total_dividend_income += adjustment

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------

    @property
    def cash(self) -> float:
        """Current cash balance."""
        return self._cash

    @property
    def holdings_value(self) -> float:
        """Market value of all open positions at the last known prices."""
        total = 0.0
        for symbol, qty in self._positions.items():
            total += qty * self._prices.get(symbol, 0.0)
        return total

    @property
    def total_value(self) -> float:
        """Cash + holdings value (the portfolio NAV)."""
        return self._cash + self.holdings_value

    @property
    def positions(self) -> Dict[str, int]:
        """Snapshot of current net positions (symbol -> quantity)."""
        return dict(self._positions)

    @property
    def history(self) -> List[PortfolioSnapshot]:
        """Trade-level equity curve — one snapshot per accepted fill."""
        return list(self._fill_history)

    @property
    def bar_history(self) -> List[PortfolioSnapshot]:
        """Continuous equity curve — one snapshot per market bar."""
        return list(self._bar_history)

    @property
    def total_dividend_income(self) -> float:
        return self._total_dividend_income

    @property
    def completed_trades(self) -> List[dict]:
        """Completed round-trip trades (commission and slippage included)."""
        return list(self._completed_trades)

    @property
    def rejected_fills(self) -> List[FillResult]:
        """Every fill that was rejected, with the reason."""
        return list(self._rejected_fills)

    @property
    def partial_fill_count(self) -> int:
        return self._partial_fill_count

    @property
    def traded_notional(self) -> float:
        """Total dollar value bought and sold (for turnover)."""
        return self._traded_notional

    @property
    def initial_cash(self) -> float:
        return self._initial_cash

    @property
    def total_commission_paid(self) -> float:
        return self._total_commission_paid

    @property
    def realized_pnl(self) -> float:
        """Net P&L of all completed round trips."""
        return sum(t["pnl"] for t in self._completed_trades)

    @property
    def open_positions(self) -> List[dict]:
        """
        One row per open position: quantity, average cost (commission included),
        last price, market value, and unrealized P&L.
        """
        rows: List[dict] = []
        for symbol in sorted(self._lots):
            lots = self._lots[symbol]
            qty  = sum(l["qty"] for l in lots)
            if qty <= 0:
                continue
            cost  = sum(l["qty"] * (l["price"] + l["comm_ps"]) for l in lots)
            price = self._prices.get(symbol, 0.0)
            value = qty * price
            rows.append({
                "symbol":         symbol,
                "quantity":       qty,
                "avg_cost":       cost / qty,
                "last_price":     price,
                "market_value":   value,
                "unrealized_pnl": value - cost,
                "unrealized_return": (value - cost) / cost if cost > 0 else 0.0,
            })
        return rows

    @property
    def unrealized_pnl(self) -> float:
        """Mark-to-market P&L of open positions, net of entry costs."""
        return sum(r["unrealized_pnl"] for r in self.open_positions)

    def position(self, symbol: str) -> int:
        """Net quantity held for a symbol (0 if flat)."""
        return self._positions.get(symbol, 0)

    def last_price(self, symbol: str) -> Optional[float]:
        """Last market price seen for a symbol, or None."""
        return self._prices.get(symbol)

    def __repr__(self) -> str:
        return (
            f"Portfolio("
            f"cash={self._cash:.2f}, "
            f"holdings={self.holdings_value:.2f}, "
            f"total={self.total_value:.2f})"
        )
