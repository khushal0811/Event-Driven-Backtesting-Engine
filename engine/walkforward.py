"""
walkforward.py - Walk-forward (out-of-sample) validation.

A single backtest over one date range tells you how a strategy would have done on data
you already looked at. If you also tune its parameters on that same range, the result is
flattered by hindsight. Walk-forward validation checks for that:

  1. Cut the date range into consecutive folds. Each fold has a TRAIN window followed
     immediately by a TEST window that does not overlap it.
  2. On the train window, run every parameter combination in the grid and keep the one
     with the best objective (Sharpe ratio by default).
  3. Run that single chosen combination, untouched, on the test window. The test window
     is data the choice never saw.
  4. Move forward by one test window and repeat.

The numbers to read are the test-window results, and the gap between train and test.
A large gap means the parameters were fitted to noise.

Honest limits:
  - Each window is a fresh run: it starts with the initial capital and the strategy
    indicators warm up inside the window, so the first bars of every window cannot
    trade. Keep test windows long enough that this matters little.
  - The stitched out-of-sample return compounds the test windows as if capital carried
    over from one to the next. It is a summary, not a single continuous account.
  - Choosing the objective and the grid is still a choice the researcher makes. This
    tool reduces overfitting to the parameters; it cannot remove it.
"""

import itertools
import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from engine.config import BacktestConfig
from engine.metrics import MetricsResult


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class FoldResult:
    """What happened in one train/test fold."""
    fold:             int
    train_start:      date
    train_end:        date
    test_start:       date
    test_end:         date
    best_parameters:  Dict[str, Any]
    train_objective:  Optional[float]    # objective of the chosen parameters on the train window
    test_objective:   Optional[float]    # objective of the same parameters on the test window
    train_return:     float
    test_return:      float
    test_trades:      int
    combinations_tried: int


@dataclass
class WalkForwardResult:
    """All folds plus the summary numbers a reader actually wants."""
    objective:          str
    anchored:           bool
    folds:              List[FoldResult] = field(default_factory=list)

    @property
    def mean_train_objective(self) -> Optional[float]:
        return _mean([f.train_objective for f in self.folds])

    @property
    def mean_test_objective(self) -> Optional[float]:
        return _mean([f.test_objective for f in self.folds])

    @property
    def objective_degradation(self) -> Optional[float]:
        """
        Train objective minus test objective, averaged over folds. Positive means the
        strategy did worse on data it had not seen. Near zero is what you hope for.
        """
        gaps = [
            f.train_objective - f.test_objective
            for f in self.folds
            if f.train_objective is not None and f.test_objective is not None
        ]
        return _mean(gaps)

    @property
    def stitched_test_return(self) -> float:
        """Test-window returns compounded back to back."""
        growth = 1.0
        for f in self.folds:
            growth *= 1.0 + f.test_return
        return growth - 1.0

    @property
    def profitable_test_folds(self) -> int:
        return sum(1 for f in self.folds if f.test_return > 0)

    def summary(self) -> str:
        lines = [
            f"Walk-forward ({'anchored' if self.anchored else 'rolling'} train window, "
            f"objective = {self.objective}, {len(self.folds)} folds)",
            "",
            f"{'fold':>4}  {'train window':<24} {'test window':<24} "
            f"{'train obj':>9} {'test obj':>9} {'test ret':>9}  best parameters",
        ]
        for f in self.folds:
            lines.append(
                f"{f.fold:>4}  {f.train_start} to {f.train_end}  "
                f"{f.test_start} to {f.test_end}  "
                f"{_fmt(f.train_objective):>9} {_fmt(f.test_objective):>9} "
                f"{f.test_return * 100:>8.2f}%  {f.best_parameters}"
            )
        lines += [
            "",
            f"Mean train {self.objective}:      {_fmt(self.mean_train_objective)}",
            f"Mean test  {self.objective}:      {_fmt(self.mean_test_objective)}",
            f"Average degradation (train - test): {_fmt(self.objective_degradation)}",
            f"Stitched out-of-sample return:      {self.stitched_test_return * 100:.2f}%",
            f"Profitable test folds:              {self.profitable_test_folds} of {len(self.folds)}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def make_folds(
    start:       date,
    end:         date,
    train_days:  int,
    test_days:   int,
    anchored:    bool = False,
) -> List[Dict[str, date]]:
    """
    Cut [start, end] into consecutive train/test windows.

    Windows are calendar-day based. A test window starts the day after its train window
    ends, and the next fold's test window starts the day after this one ends, so test
    windows never overlap each other or any train window used for the same fold.

    anchored=False: the train window slides forward (fixed length).
    anchored=True : the train window always starts at `start` and grows.

    Returns an empty list if the range is too short for even one fold.
    """
    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days and test_days must be positive.")

    folds: List[Dict[str, date]] = []
    test_start = start + timedelta(days=train_days)
    while True:
        test_end = test_start + timedelta(days=test_days - 1)
        if test_end > end:
            break
        train_end = test_start - timedelta(days=1)
        train_start = start if anchored else train_end - timedelta(days=train_days - 1)
        folds.append({
            "train_start": train_start, "train_end": train_end,
            "test_start":  test_start,  "test_end":  test_end,
        })
        test_start = test_end + timedelta(days=1)
    return folds


def walk_forward(
    base_config:  BacktestConfig,
    param_grid:   Dict[str, Sequence[Any]],
    data_dir:     Optional[str] = None,
    train_days:   int = 730,
    test_days:    int = 182,
    objective:    str = "sharpe_ratio",
    anchored:     bool = False,
    runner:       Optional[Callable[..., MetricsResult]] = None,
) -> WalkForwardResult:
    """
    Run walk-forward validation.

    Args:
        base_config : The backtest to validate. Its start_date and end_date are the
                      full range that gets cut into folds. Its strategy.parameters are
                      the defaults; anything in param_grid overrides them.
        param_grid  : Parameter name -> list of values to try, for example
                      {"short_window": [5, 10], "long_window": [20, 50]}. Combinations
                      that the strategy itself rejects (for example short >= long) are
                      skipped. Use an empty grid to validate fixed parameters.
        data_dir    : Parquet directory, passed through to the engine.
        train_days  : Calendar days in each train window.
        test_days   : Calendar days in each test window.
        objective   : Name of a MetricsResult field to maximise, e.g. "sharpe_ratio",
                      "total_return", "calmar_ratio". A missing value counts as worst.
        anchored    : Grow the train window from the start instead of sliding it.
        runner      : Function with the signature of run_backtest_from_config. Only
                      replace it in tests.

    Raises:
        ValueError: bad grid or objective, or a date range too short for one fold.
    """
    if runner is None:
        from run_backtest import run_backtest_from_config
        runner = run_backtest_from_config

    if objective not in MetricsResult.__dataclass_fields__:
        raise ValueError(f"Unknown objective {objective!r}: not a MetricsResult field.")
    for name, values in param_grid.items():
        if not list(values):
            raise ValueError(f"param_grid[{name!r}] is empty.")

    start = _as_date(base_config.start_date)
    end   = _as_date(base_config.end_date)
    windows = make_folds(start, end, train_days, test_days, anchored)
    if not windows:
        raise ValueError(
            f"Date range {start} to {end} is too short for one fold of "
            f"{train_days} train days + {test_days} test days."
        )

    names  = list(param_grid)
    combos = [dict(zip(names, vals)) for vals in itertools.product(*(param_grid[n] for n in names))]
    if not combos:
        combos = [{}]

    result = WalkForwardResult(objective=objective, anchored=anchored)

    for i, w in enumerate(windows, start=1):
        best_combo, best_train, best_score, tried = None, None, -math.inf, 0

        for combo in combos:
            train_cfg = _window_config(base_config, combo, w["train_start"], w["train_end"])
            try:
                metrics = runner(train_cfg, data_dir=data_dir)
            except ValueError:
                continue                     # the strategy rejected this combination
            tried += 1
            score = _score(metrics, objective)
            if best_combo is None or score > best_score:
                best_combo, best_train, best_score = combo, metrics, score

        if best_combo is None:
            raise ValueError(f"Fold {i}: no parameter combination could be run.")

        test_cfg = _window_config(base_config, best_combo, w["test_start"], w["test_end"])
        test = runner(test_cfg, data_dir=data_dir)

        result.folds.append(FoldResult(
            fold=i,
            train_start=w["train_start"], train_end=w["train_end"],
            test_start=w["test_start"],   test_end=w["test_end"],
            best_parameters=dict(best_combo),
            train_objective=_value(best_train, objective),
            test_objective=_value(test, objective),
            train_return=best_train.total_return,
            test_return=test.total_return,
            test_trades=test.total_trades,
            combinations_tried=tried,
        ))

    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _window_config(base: BacktestConfig, combo: Dict[str, Any], start: date, end: date) -> BacktestConfig:
    strategy = replace(base.strategy, parameters={**(base.strategy.parameters or {}), **combo})
    return replace(base, strategy=strategy, start_date=start, end_date=end)


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


def _value(metrics: MetricsResult, objective: str) -> Optional[float]:
    v = getattr(metrics, objective, None)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def _score(metrics: MetricsResult, objective: str) -> float:
    v = _value(metrics, objective)
    return -math.inf if v is None else v


def _mean(values: List[Optional[float]]) -> Optional[float]:
    real = [v for v in values if v is not None]
    return sum(real) / len(real) if real else None


def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.3f}"
