"""
metrics.py — Performance metrics for the backtesting engine.

Consumes the Portfolio's equity curve (list of PortfolioSnapshots) and
computes standard performance metrics used in quantitative finance.

Computed metrics:
  - Total return         : (final_value - initial_value) / initial_value
  - Annualised Sharpe    : mean(daily_returns) / std(daily_returns) * sqrt(252)
  - Max drawdown         : largest peak-to-trough decline in portfolio value
  - CAGR                 : compound annual growth rate
  - Volatility           : annualised standard deviation of returns
  - Win rate             : fraction of profitable trades
  - Alpha                : strategy return minus benchmark return

Usage:
    metrics = compute_metrics(
        bar_history=portfolio.bar_history,
        fill_history=portfolio.history,
        initial_cash=100_000,
    )
    print(metrics)
"""

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from engine.portfolio import PortfolioSnapshot


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MetricsResult:
    """
    Immutable summary of backtest performance.

    Attributes:
        total_return              : Net return as a decimal (0.15 = +15%).
        sharpe_ratio              : Annualised Sharpe ratio (risk-free rate = 0).
                                    None if fewer than 2 equity snapshots exist.
        max_drawdown              : Largest peak-to-trough drawdown as a positive
                                    decimal (0.10 = -10% from peak). 0.0 if flat.
        initial_value             : Starting portfolio NAV.
        final_value               : Ending portfolio NAV.
        total_snapshots           : Number of equity curve data points used.
        cagr                      : Compound annual growth rate.
        volatility                : Annualised standard deviation of returns.
        win_rate                  : Fraction of profitable trades.
        total_trades              : Number of completed round-trip trades.
        avg_trade_return          : Average return per trade.
        total_dividend_income     : Total dividends received in dollars.
        price_return              : Return excluding dividends.
        total_return_with_dividends : Return including dividend income.
        benchmark_return          : Benchmark (e.g. SPY) total return.
        alpha                     : Strategy return minus benchmark return. This is an
                                    EXCESS return, not Jensen's alpha (see
                                    `excess_return`, `beta` and `jensens_alpha`).

    Added fields:
        excess_return    : Same number as `alpha`, under its honest name.
        beta             : Sensitivity of the strategy's daily returns to the
                           benchmark's (OLS slope). None without a benchmark.
        jensens_alpha    : Annualised intercept of that regression: return the
                           strategy earned that beta to the benchmark does not explain.
        sortino_ratio    : Like Sharpe, but only downside volatility counts.
        calmar_ratio     : CAGR divided by max drawdown.
        profit_factor    : Gross profit / gross loss over completed trades.
        avg_win, avg_loss: Average P&L of winning / losing trades (loss is negative).
        exposure         : Average fraction of equity invested over the backtest.
        turnover         : Annualised traded value as a multiple of average equity.
        open_positions   : Positions still open at the end.
        unrealized_pnl   : P&L on those positions, net of entry costs.
        rejected_orders  : Orders the portfolio refused (reason is emitted live).
        partial_fills    : Orders filled for less than requested.
        dropped_signals  : Signals that never became an order.
        unfilled_orders  : Orders still waiting for a next bar when data ended.
        skipped_symbols  : Requested symbols that had no data.
        traded_notional  : Total dollars bought and sold.
    """
    # Existing fields — unchanged
    total_return:    float
    sharpe_ratio:    Optional[float]
    max_drawdown:    float
    initial_value:   float
    final_value:     float
    total_snapshots: int

    # New fields
    cagr:                      Optional[float] = None
    volatility:                Optional[float] = None
    win_rate:                  Optional[float] = None
    total_trades:              int = 0
    avg_trade_return:          Optional[float] = None
    total_dividend_income:     float = 0.0
    price_return:              float = 0.0
    total_return_with_dividends: float = 0.0
    benchmark_return:          Optional[float] = None
    alpha:                     Optional[float] = None
    total_commission_paid:     float = 0.0

    excess_return:    Optional[float] = None
    beta:             Optional[float] = None
    jensens_alpha:    Optional[float] = None
    sortino_ratio:    Optional[float] = None
    calmar_ratio:     Optional[float] = None
    profit_factor:    Optional[float] = None
    avg_win:          Optional[float] = None
    avg_loss:         Optional[float] = None
    exposure:         Optional[float] = None
    turnover:         Optional[float] = None
    open_positions:   int   = 0
    unrealized_pnl:   float = 0.0
    rejected_orders:  int   = 0
    partial_fills:    int   = 0
    dropped_signals:  int   = 0
    unfilled_orders:  int   = 0
    skipped_symbols:  List[str] = field(default_factory=list)
    traded_notional:  float = 0.0

    def __str__(self) -> str:
        sharpe    = f"{self.sharpe_ratio:.4f}"  if self.sharpe_ratio is not None else "N/A"
        cagr      = f"{self.cagr*100:+.2f}%"   if self.cagr is not None else "N/A"
        vol       = f"{self.volatility*100:.2f}%" if self.volatility is not None else "N/A"
        win       = f"{self.win_rate*100:.1f}%"   if self.win_rate is not None else "N/A"
        bench     = f"{self.benchmark_return*100:+.2f}%" if self.benchmark_return is not None else "N/A"
        alpha_str = f"{self.alpha*100:+.2f}%"   if self.alpha is not None else "N/A"
        return (
            f"\n{'='*44}\n"
            f"  Backtest Performance Summary\n"
            f"{'='*44}\n"
            f"  Initial Value        : ${self.initial_value:>12,.2f}\n"
            f"  Final Value          : ${self.final_value:>12,.2f}\n"
            f"  Price Return         : {self.price_return * 100:>+12.2f}%\n"
            f"  Dividend Income      : ${self.total_dividend_income:>12,.2f}\n"
            f"  Total Return         : {self.total_return_with_dividends * 100:>+12.2f}%\n"
            f"  CAGR                 : {cagr:>13}\n"
            f"  Sharpe Ratio         : {sharpe:>13}\n"
            f"  Max Drawdown         : {self.max_drawdown * 100:>12.2f}%\n"
            f"  Volatility (Ann.)    : {vol:>13}\n"
            f"  Win Rate             : {win:>13}\n"
            f"  Round Trips          : {self.total_trades:>13}\n"
            f"  Open Positions       : {self.open_positions:>13}\n"
            f"  Benchmark Return     : {bench:>13}\n"
            f"  Excess Return        : {alpha_str:>13}\n"
            f"{'='*44}"
        )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def compute_metrics(
    bar_history:      List[PortfolioSnapshot],
    fill_history:     List[PortfolioSnapshot],
    initial_cash:     float,
    start_date:       Optional[datetime] = None,
    end_date:         Optional[datetime] = None,
    dividend_income:  float = 0.0,
    benchmark_return: Optional[float] = None,
    trades:           Optional[List[dict]] = None,
    interval:         str = "1d",
    total_commission_paid: float = 0.0,
    benchmark_closes: Optional[List[float]] = None,
    open_positions:   int   = 0,
    unrealized_pnl:   float = 0.0,
    rejected_orders:  int   = 0,
    partial_fills:    int   = 0,
    dropped_signals:  int   = 0,
    unfilled_orders:  int   = 0,
    skipped_symbols:  Optional[List[str]] = None,
    traded_notional:  float = 0.0,
    risk_free_rate:   float = 0.0,
) -> MetricsResult:
    """
    Compute performance metrics from equity curve data.

    Args:
        bar_history      : Every-bar PortfolioSnapshots (continuous equity curve).
        fill_history     : Fill-only PortfolioSnapshots (trade-level equity curve).
        initial_cash     : The portfolio's starting capital.
        start_date       : Backtest start date (for CAGR calculation).
        end_date         : Backtest end date (for CAGR calculation).
        dividend_income  : Total dividend income in dollars.
        benchmark_return : Benchmark total return (optional).
        trades           : List of trade dicts with 'pnl' and 'return' keys (optional).
        interval         : Bar interval (e.g. "1d", "1h", "15m", "1m").
        benchmark_closes : Benchmark closes aligned to bar_history, for beta/alpha.
        risk_free_rate   : Annual risk-free rate used by Sharpe and Sortino (default 0).

    Returns:
        MetricsResult with all computed metrics.
    """
    # Use bar_history for continuous metrics, fall back to fill_history
    history = bar_history if bar_history else fill_history

    if not history:
        return MetricsResult(
            total_return    = 0.0,
            sharpe_ratio    = None,
            max_drawdown    = 0.0,
            initial_value   = initial_cash,
            final_value     = initial_cash,
            total_snapshots = 0,
            total_commission_paid = total_commission_paid,
            skipped_symbols = list(skipped_symbols or []),
        )

    equity_curve = [snap.total_value for snap in history]
    final_value  = equity_curve[-1]

    # Derive dates from history if not provided
    if start_date is None and history:
        start_date = history[0].timestamp
    if end_date is None and history:
        end_date = history[-1].timestamp

    # Core metrics
    total_ret    = _total_return(initial_cash, final_value)
    price_ret    = _total_return(initial_cash, final_value - dividend_income)
    total_w_div  = _total_return(initial_cash, final_value)

    # Alpha
    alpha = None
    if benchmark_return is not None:
        alpha = total_w_div - benchmark_return

    cagr_value = _cagr(initial_cash, final_value, start_date, end_date)
    max_dd     = _max_drawdown(equity_curve)
    beta, jensen = _beta_and_alpha(equity_curve, benchmark_closes, interval, risk_free_rate)
    years = (
        (end_date - start_date).days / 365.25
        if start_date and end_date else 0.0
    )
    avg_equity = sum(equity_curve) / len(equity_curve)

    return MetricsResult(
        total_return              = total_ret,
        sharpe_ratio              = _sharpe_ratio(equity_curve, interval, risk_free_rate),
        max_drawdown              = max_dd,
        initial_value             = initial_cash,
        final_value               = final_value,
        total_snapshots           = len(history),
        cagr                      = cagr_value,
        volatility                = _annualised_volatility(equity_curve, interval),
        win_rate                  = _win_rate(trades),
        total_trades              = len(trades) if trades else 0,
        avg_trade_return          = _avg_trade_return(trades),
        total_dividend_income     = dividend_income,
        price_return              = price_ret,
        total_return_with_dividends = total_w_div,
        benchmark_return          = benchmark_return,
        alpha                     = alpha,
        total_commission_paid     = total_commission_paid,
        excess_return             = alpha,
        beta                      = beta,
        jensens_alpha             = jensen,
        sortino_ratio             = _sortino_ratio(equity_curve, interval, risk_free_rate),
        calmar_ratio              = (cagr_value / max_dd) if (cagr_value is not None and max_dd > 0) else None,
        profit_factor             = _profit_factor(trades),
        avg_win                   = _avg_pnl(trades, winners=True),
        avg_loss                  = _avg_pnl(trades, winners=False),
        exposure                  = _exposure(history),
        turnover                  = (traded_notional / avg_equity / years) if (years > 0 and avg_equity > 0) else None,
        open_positions            = open_positions,
        unrealized_pnl            = unrealized_pnl,
        rejected_orders           = rejected_orders,
        partial_fills             = partial_fills,
        dropped_signals           = dropped_signals,
        unfilled_orders           = unfilled_orders,
        skipped_symbols           = list(skipped_symbols or []),
        traded_notional           = traded_notional,
    )


# ---------------------------------------------------------------------------
# Internal calculation helpers
# ---------------------------------------------------------------------------

def _total_return(initial: float, final: float) -> float:
    """(final - initial) / initial"""
    if initial == 0.0:
        return 0.0
    return (final - initial) / initial


def _get_annualization_factor(interval: str) -> float:
    """Return number of bar periods in a trading year for the given interval."""
    factor_map = {
        "1m":  252.0 * 390.0,
        "2m":  252.0 * 195.0,
        "5m":  252.0 * 78.0,
        "15m": 252.0 * 26.0,
        "30m": 252.0 * 13.0,
        "1h":  252.0 * 7.0,
        "1d":  252.0,
    }
    return factor_map.get(interval, 252.0)


def _period_returns(equity_curve: List[float]) -> List[float]:
    """Period-over-period returns of the equity curve."""
    returns: List[float] = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1]
        returns.append(0.0 if prev == 0.0 else (equity_curve[i] - prev) / prev)
    return returns


def _sharpe_ratio(
    equity_curve: List[float], interval: str = "1d", risk_free_rate: float = 0.0
) -> Optional[float]:
    """
    Annualised Sharpe ratio: mean excess return over its standard deviation, scaled
    by sqrt(periods per year). Uses the sample standard deviation (ddof=1), the same
    as `volatility`, so the two numbers are consistent.

    Returns None with fewer than 3 data points, or when returns do not vary
    (Sharpe is undefined for a flat equity curve).
    """
    returns = _period_returns(equity_curve)
    n = len(returns)
    if n < 2:
        return None

    ann_factor = _get_annualization_factor(interval)
    rf_per_period = risk_free_rate / ann_factor
    excess = [r - rf_per_period for r in returns]
    mean = sum(excess) / n
    variance = sum((r - mean) ** 2 for r in excess) / (n - 1)
    std = math.sqrt(variance)
    if std == 0.0:
        return None
    return (mean / std) * math.sqrt(ann_factor)


def _sortino_ratio(
    equity_curve: List[float], interval: str = "1d", risk_free_rate: float = 0.0
) -> Optional[float]:
    """Annualised Sortino ratio: only downside deviation counts as risk."""
    returns = _period_returns(equity_curve)
    n = len(returns)
    if n < 2:
        return None
    ann_factor = _get_annualization_factor(interval)
    rf_per_period = risk_free_rate / ann_factor
    excess = [r - rf_per_period for r in returns]
    mean = sum(excess) / n
    downside = math.sqrt(sum(min(r, 0.0) ** 2 for r in excess) / n)
    if downside == 0.0:
        return None
    return (mean / downside) * math.sqrt(ann_factor)


def _beta_and_alpha(
    equity_curve: List[float],
    benchmark_closes: Optional[List[float]],
    interval: str,
    risk_free_rate: float = 0.0,
):
    """
    OLS regression of the strategy's period returns on the benchmark's.

    Returns (beta, annualised Jensen's alpha), or (None, None) when there is no
    usable benchmark. Periods where the benchmark price is missing are skipped.
    """
    if not benchmark_closes or len(benchmark_closes) != len(equity_curve):
        return None, None

    xs: List[float] = []
    ys: List[float] = []
    for i in range(1, len(equity_curve)):
        b0, b1 = benchmark_closes[i - 1], benchmark_closes[i]
        e0, e1 = equity_curve[i - 1], equity_curve[i]
        if not b0 or not b1 or b0 != b0 or b1 != b1 or e0 == 0.0:
            continue
        xs.append((b1 - b0) / b0)
        ys.append((e1 - e0) / e0)

    n = len(xs)
    if n < 3:
        return None, None
    mx, my = sum(xs) / n, sum(ys) / n
    var_x = sum((x - mx) ** 2 for x in xs) / (n - 1)
    if var_x == 0.0:
        return None, None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)
    beta = cov / var_x

    ann = _get_annualization_factor(interval)
    rf = risk_free_rate / ann
    alpha_per_period = (my - rf) - beta * (mx - rf)
    return beta, alpha_per_period * ann


def _profit_factor(trades: Optional[List[dict]]) -> Optional[float]:
    """Gross profit divided by gross loss. None without at least one loss."""
    if not trades:
        return None
    gross_win  = sum(t["pnl"] for t in trades if t.get("pnl", 0) > 0)
    gross_loss = -sum(t["pnl"] for t in trades if t.get("pnl", 0) < 0)
    if gross_loss == 0.0:
        return None
    return gross_win / gross_loss


def _avg_pnl(trades: Optional[List[dict]], winners: bool) -> Optional[float]:
    """Average P&L of winning (or losing) trades."""
    if not trades:
        return None
    picked = [t["pnl"] for t in trades if t.get("pnl", 0) != 0 and (t["pnl"] > 0) == winners]
    return sum(picked) / len(picked) if picked else None


def _exposure(history: list) -> Optional[float]:
    """Average fraction of equity held in positions, over the equity curve."""
    if not history:
        return None
    fractions = [
        (snap.holdings_value / snap.total_value) if snap.total_value > 0 else 0.0
        for snap in history
    ]
    return sum(fractions) / len(fractions)


def _max_drawdown(equity_curve: List[float]) -> float:
    """
    Maximum peak-to-trough drawdown as a positive decimal.

    Scans the equity curve once, tracking the running peak.
    Returns 0.0 if the curve never declines.
    """
    peak        = equity_curve[0]
    max_dd      = 0.0

    for value in equity_curve:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak if peak > 0 else 0.0
        if drawdown > max_dd:
            max_dd = drawdown

    return max_dd


def _cagr(
    initial: float, final: float,
    start_date: Optional[datetime], end_date: Optional[datetime]
) -> Optional[float]:
    """Compound Annual Growth Rate."""
    if not start_date or not end_date or initial <= 0:
        return None
    years = (end_date - start_date).days / 365.25
    if years <= 0:
        return None
    return (final / initial) ** (1.0 / years) - 1.0


def _annualised_volatility(equity_curve: List[float], interval: str = "1d") -> Optional[float]:
    """Annualised standard deviation of period returns."""
    if len(equity_curve) < 2:
        return None
    returns = [
        (equity_curve[i] - equity_curve[i-1]) / equity_curve[i-1]
        for i in range(1, len(equity_curve))
        if equity_curve[i-1] != 0.0
    ]
    if len(returns) < 2:
        return None
    n    = len(returns)
    mean = sum(returns) / n
    variance = sum((r - mean) ** 2 for r in returns) / (n - 1)  # sample std
    
    ann_factor = _get_annualization_factor(interval)
    return math.sqrt(variance) * math.sqrt(ann_factor)


def _win_rate(trades: Optional[List[dict]]) -> Optional[float]:
    """Fraction of trades with positive P&L."""
    if not trades:
        return None
    winners = [t for t in trades if t.get("pnl", 0) > 0]
    return len(winners) / len(trades)


def _avg_trade_return(trades: Optional[List[dict]]) -> Optional[float]:
    """Average return per completed round-trip trade."""
    if not trades:
        return None
    returns = [t.get("return", 0.0) for t in trades]
    return sum(returns) / len(returns)
