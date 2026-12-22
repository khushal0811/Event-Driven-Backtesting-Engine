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

import contextlib
import inspect
import io
import itertools
import json
import math
import threading
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from engine.config import BacktestConfig
from engine.metrics import MetricsResult
from engine.strategy import STRATEGY_REGISTRY, build_strategy


class WalkForwardCancelled(Exception):
    """Raised when the shutdown_event is set while a walk-forward run is in progress."""


# Above this many combinations per fold, summary() warns about multiple testing.
MANY_COMBINATIONS = 50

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
    combinations_tried: int                  # combinations in the grid
    combinations_ran:   int = 0              # combinations the strategy accepted and that ran on the train window
    # Objective of every combination on this fold's train window, keyed by the combination
    # as sorted-key JSON. Every combination is scored here, so this is what ranks the grid.
    combination_train_objective: Dict[str, Optional[float]] = field(default_factory=dict)
    # Objective on the test window. Only the combination chosen on the train window is ever
    # run there (running the rest would turn the test window into a second selection
    # window), so this holds a single entry.
    combination_test_objective: Dict[str, Optional[float]] = field(default_factory=dict)


@dataclass
class WalkForwardResult:
    """All folds plus the summary numbers a reader actually wants."""
    objective:          str
    anchored:           bool
    folds:              List[FoldResult] = field(default_factory=list)
    warnings:           List[str] = field(default_factory=list)
    unused_tail_days:   int = 0                  # days after the last test window that no fold covers
    combos_per_fold:    int = 0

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

    def top_combinations(self, n: int, key: str = "mean_test") -> List[Dict[str, Any]]:
        """
        The top-n parameter combinations, best first.

        key="mean_test"  : mean test objective over the folds in which the combination was
                           chosen and then run on the unseen test window. Combinations that
                           were never chosen have no test number and are left out.
        key="mean_train" : mean train objective over every fold. Every combination has one,
                           but it is an in-sample number.

        Each entry has "parameters", "mean_train", "mean_test", "folds_chosen".
        """
        if key not in ("mean_test", "mean_train"):
            raise ValueError("key must be 'mean_test' or 'mean_train'.")

        train: Dict[str, List[Optional[float]]] = {}
        test:  Dict[str, List[Optional[float]]] = {}
        for f in self.folds:
            for k, v in f.combination_train_objective.items():
                train.setdefault(k, []).append(v)
            for k, v in f.combination_test_objective.items():
                test.setdefault(k, []).append(v)

        rows = []
        for k in train:
            row = {
                "parameters":   json.loads(k),
                "mean_train":   _mean(train[k]),
                "mean_test":    _mean(test.get(k, [])),
                "folds_chosen": len(test.get(k, [])),
            }
            if row[key] is not None:
                rows.append(row)
        rows.sort(key=lambda r: r[key], reverse=True)
        return rows[:max(0, n)]

    def summary(self) -> str:
        lines = [
            f"Walk-forward ({'anchored' if self.anchored else 'rolling'} train window, "
            f"objective = {self.objective}, {len(self.folds)} folds, "
            f"{self.combos_per_fold} combinations per fold)",
            "",
            f"{'fold':>4}  {'train window':<24} {'test window':<24} "
            f"{'combos':>6} {'train obj':>9} {'test obj':>9} {'test ret':>9}  best parameters",
        ]
        for f in self.folds:
            lines.append(
                f"{f.fold:>4}  {f.train_start} to {f.train_end}  "
                f"{f.test_start} to {f.test_end}  "
                f"{f.combinations_ran:>6} "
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
        if self.combos_per_fold > MANY_COMBINATIONS:
            lines += [
                "",
                f"Caution: {self.combos_per_fold} combinations were compared on every train window. "
                "The more you try, the more likely the winner is luck. "
                "Judge the result by the degradation above, not by the train objective.",
            ]
        for w in self.warnings:
            lines.append(f"Warning: {w}")
        if self.unused_tail_days:
            lines.append(f"Note: the last {self.unused_tail_days} day(s) of the range fall after the final test window and were not used.")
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
    embargo_days: int = 0,
) -> List[Dict[str, date]]:
    """
    Cut [start, end] into consecutive train/test windows.

    All lengths are calendar days, not trading days. A test window starts the day after
    its train window ends (plus embargo_days, if any), and the next fold's test window
    starts the day after this one ends, so test windows never overlap each other or any
    train window used for the same fold.

    anchored=False: the train window slides forward (fixed length).
    anchored=True : the train window always starts at `start` and grows.
    embargo_days  : calendar days left empty between the end of train and the start of
                    test. Use it when the strategy's indicators look back over a long
                    window, so the last train bars do not leak into the first test bars.

    Returns an empty list if the range is too short for even one fold.
    """
    if train_days <= 0 or test_days <= 0:
        raise ValueError("train_days and test_days must be positive.")
    if embargo_days < 0:
        raise ValueError("embargo_days must be >= 0.")

    folds: List[Dict[str, date]] = []
    test_start = start + timedelta(days=train_days + embargo_days)
    while True:
        test_end = test_start + timedelta(days=test_days - 1)
        if test_end > end:
            break
        train_end = test_start - timedelta(days=1 + embargo_days)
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
    embargo_days: int = 0,
    quiet:        bool = True,
    max_combos:   int = 200,
    on_progress:  Optional[Callable[[dict], None]] = None,
    shutdown_event: Optional[threading.Event] = None,
    runner:       Optional[Callable[..., MetricsResult]] = None,
    on_fold:      Optional[Callable[[FoldResult], None]] = None,
) -> WalkForwardResult:
    """
    Run walk-forward validation.

    Args:
        base_config : The backtest to validate. Its start_date and end_date are the
                      full range that gets cut into folds. Its strategy.parameters are
                      the defaults; anything in param_grid overrides them.
        param_grid  : Parameter name -> list of values to try, for example
                      {"short_window": [5, 10], "long_window": [20, 50]}. Names must be
                      constructor arguments of the strategy. Combinations that the
                      strategy itself rejects (for example short >= long) are skipped.
                      Use an empty grid to validate fixed parameters.
        data_dir    : Parquet directory, passed through to the engine.
        train_days  : Calendar days in each train window.
        test_days   : Calendar days in each test window.
        objective   : Name of a MetricsResult field to maximise, e.g. "sharpe_ratio",
                      "total_return", "calmar_ratio". A missing value counts as worst.
        anchored    : Grow the train window from the start instead of sliding it.
        embargo_days: Calendar days left empty between train and test (see make_folds).
        quiet       : Swallow anything the runner prints. Uses contextlib.redirect_stdout,
                      which swaps a process-wide stream: pass False when several
                      walk-forward runs share a process in different threads.
        max_combos  : Refuse grids with more combinations than this, before running any.
        on_progress : Called with {"phase", "fold", "total_folds", "combo", "total_combos"}
                      before each train run ("train") and before each test run ("test",
                      with combo = total_combos = 1).
        shutdown_event : A threading.Event. When set, the run stops with
                      WalkForwardCancelled before the next fold or combination.
        runner      : Function with the signature of run_backtest_from_config. Only
                      replace it in tests.
        on_fold     : Called with each FoldResult as soon as its fold is finished.

    Raises:
        ValueError: bad grid, objective or embargo, a grid over max_combos, a date range
                    too short for one fold, or a fold where nothing could be scored.
                    Errors the engine raises while running (missing data and so on) are
                    not caught here.
        WalkForwardCancelled: shutdown_event was set.
    """
    _validate_grid_keys(base_config.strategy.type, param_grid)

    if runner is None:
        from run_backtest import run_backtest_from_config
        runner = run_backtest_from_config

    if objective not in MetricsResult.__dataclass_fields__:
        raise ValueError(f"Unknown objective {objective!r}: not a MetricsResult field.")
    for name, values in param_grid.items():
        if not list(values):
            raise ValueError(f"param_grid[{name!r}] is empty.")

    n_combos = math.prod(len(list(v)) for v in param_grid.values()) if param_grid else 1
    if n_combos > max_combos:
        raise ValueError(
            f"The grid has {n_combos} combinations, over the limit of {max_combos}. "
            "Shrink the grid or raise max_combos."
        )

    start = _as_date(base_config.start_date)
    end   = _as_date(base_config.end_date)
    windows = make_folds(start, end, train_days, test_days, anchored, embargo_days)
    if not windows:
        raise ValueError(
            f"Date range {start} to {end} is too short for one fold of "
            f"{train_days} train days + {test_days} test days."
        )

    names  = list(param_grid)
    combos = [dict(zip(names, vals)) for vals in itertools.product(*(param_grid[n] for n in names))]
    if not combos:
        combos = [{}]

    # Ask the strategy once which combinations it accepts. Only that rejection is
    # skipped; anything the engine raises while actually running propagates.
    runnable, rejections = [], []
    for combo in combos:
        merged = {**(base_config.strategy.parameters or {}), **combo}
        try:
            build_strategy({"type": base_config.strategy.type, "parameters": merged})
        except (ValueError, TypeError) as e:
            rejections.append(f"{combo}: {e}")
        else:
            runnable.append(combo)

    result = WalkForwardResult(
        objective=objective, anchored=anchored, combos_per_fold=len(combos),
        unused_tail_days=(end - windows[-1]["test_end"]).days,
    )
    if len(windows) < 3:
        result.warnings.append(
            f"Only {len(windows)} fold(s): the range is short for meaningful walk-forward validation."
        )

    if not runnable:
        raise ValueError(
            "Fold 1: no parameter combination could be run. "
            f"The strategy rejected every combination, for example {rejections[0]}"
        )

    def _check_cancelled() -> None:
        if shutdown_event is not None and shutdown_event.is_set():
            raise WalkForwardCancelled("Walk-forward run was cancelled.")

    def _emit(phase: str, fold: int, combo: int, total_combos: int) -> None:
        if on_progress is not None:
            on_progress({
                "phase": phase, "fold": fold, "total_folds": len(windows),
                "combo": combo, "total_combos": total_combos,
            })

    def _run(cfg: BacktestConfig) -> MetricsResult:
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                return runner(cfg, data_dir=data_dir)
        return runner(cfg, data_dir=data_dir)

    for i, w in enumerate(windows, start=1):
        _check_cancelled()
        best_combo, best_train, best_score = None, None, -math.inf
        ran = 0
        train_scores: Dict[str, Optional[float]] = {}

        for j, combo in enumerate(runnable, start=1):
            _check_cancelled()
            _emit("train", i, j, len(runnable))
            train_cfg = _window_config(base_config, combo, w["train_start"], w["train_end"])
            metrics = _run(train_cfg)
            ran += 1
            value = _value(metrics, objective)
            train_scores[_combo_key(combo)] = value
            if value is None:
                continue
            if best_combo is None or value > best_score:
                best_combo, best_train, best_score = combo, metrics, value

        if best_combo is None:
            raise ValueError(
                f"Fold {i}: {ran} combinations ran but none produced a scorable '{objective}'."
            )

        _check_cancelled()
        _emit("test", i, 1, 1)
        test_cfg = _window_config(base_config, best_combo, w["test_start"], w["test_end"])
        test = _run(test_cfg)

        fold = FoldResult(
            fold=i,
            train_start=w["train_start"], train_end=w["train_end"],
            test_start=w["test_start"],   test_end=w["test_end"],
            best_parameters=dict(best_combo),
            train_objective=_value(best_train, objective),
            test_objective=_value(test, objective),
            train_return=best_train.total_return,
            test_return=test.total_return,
            test_trades=test.total_trades,
            combinations_tried=len(combos),
            combinations_ran=ran,
            combination_train_objective=train_scores,
            combination_test_objective={_combo_key(best_combo): _value(test, objective)},
        )
        result.folds.append(fold)
        if on_fold is not None:
            on_fold(fold)

    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_grid_keys(strategy_type: str, param_grid: Dict[str, Sequence[Any]]) -> None:
    """Reject grid keys that are not constructor arguments of the strategy."""
    if strategy_type not in STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown strategy type: '{strategy_type}'. Available: {list(STRATEGY_REGISTRY)}"
        )
    sig = inspect.signature(STRATEGY_REGISTRY[strategy_type].__init__)
    good = [p for p in sig.parameters if p != "self"]
    bad = [k for k in param_grid if k not in good]
    if bad:
        raise ValueError(
            f"Unknown parameter(s) {bad}: valid keys for '{strategy_type}' are {good}"
        )


def _combo_key(combo: Dict[str, Any]) -> str:
    """A stable string for a parameter combination, readable back with json.loads."""
    return json.dumps(combo, sort_keys=True)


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
