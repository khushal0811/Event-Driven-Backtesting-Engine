"""
End-to-end fill timing, "every strategy exits", and walk-forward validation.
All data is synthetic, so no downloads are needed.
"""

import contextlib
import io
from datetime import date

import numpy as np
import pandas as pd
import pytest  # type: ignore[import-not-found]

from engine.config import BacktestConfig, StrategyConfig
from engine.events import SignalEvent, SignalType
from engine.strategy import STRATEGY_REGISTRY, Strategy
import threading

from engine.walkforward import WalkForwardCancelled, make_folds, walk_forward
from run_backtest import run_backtest_from_config


def _write(d, symbol, df):
    from market_data.storage import save_to_parquet
    save_to_parquet(df, symbol, str(d))


def _quiet(config, data_dir, msgs=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return run_backtest_from_config(config, emit_callback=(msgs.append if msgs is not None else None),
                                        data_dir=data_dir)


# ---------------------------------------------------------------------------
# Fill timing, through the whole engine
# ---------------------------------------------------------------------------

class _Scripted(Strategy):
    """Buys when it sees bar 3 close, sells when it sees bar 6 close."""
    def __init__(self, buy_at=3, sell_at=6):
        self.buy_at, self.sell_at, self.n = buy_at, sell_at, {}

    def on_market_event(self, event, queue):
        n = self.n[event.symbol] = self.n.get(event.symbol, -1) + 1
        if n == self.buy_at:
            queue.put(SignalEvent(symbol=event.symbol, signal_type=SignalType.BUY, timestamp=event.timestamp))
        elif n == self.sell_at:
            queue.put(SignalEvent(symbol=event.symbol, signal_type=SignalType.SELL, timestamp=event.timestamp))


def test_order_decided_on_a_bar_fills_at_the_next_bars_open(tmp_path, monkeypatch):
    monkeypatch.setitem(STRATEGY_REGISTRY, "scripted", _Scripted)
    idx = pd.bdate_range("2024-01-02", periods=10, tz="UTC")
    opens  = np.array([100, 101, 102, 103, 150, 151, 152, 160, 161, 162], dtype=float)
    closes = opens + 0.5
    _write(tmp_path, "AAA", pd.DataFrame({
        "timestamp": idx, "symbol": "AAA", "open": opens, "high": closes + 1,
        "low": opens - 1, "close": closes, "volume": 1e6}))

    cfg = BacktestConfig(
        symbols=["AAA"], strategy=StrategyConfig(type="scripted", parameters={}),
        start_date=date(2024, 1, 2), end_date=date(2024, 12, 31), benchmark_symbol=None,
        include_dividends=False, position_sizing="fixed", position_size=10,
        commission_value=0.0, slippage_bps=0.0)
    msgs = []
    result = _quiet(cfg, str(tmp_path), msgs)

    trades = [m for m in msgs if m["type"] == "trade"]
    buy, sell = [t for t in trades if t["side"] == "BUY"][0], [t for t in trades if t["side"] == "SELL"][0]

    # Signal on bar 3 (close 103.5) must NOT fill at 103.5; it fills at bar 4's open, 150.
    assert buy["timestamp"].startswith(idx[4].date().isoformat())
    assert buy["fill_price"] == pytest.approx(150.0)
    # Signal on bar 6 fills at bar 7's open.
    assert sell["timestamp"].startswith(idx[7].date().isoformat())
    assert sell["fill_price"] == pytest.approx(160.0)
    assert result.total_trades == 1
    assert result.final_value == pytest.approx(100_000 + 10 * (160.0 - 150.0))


def test_signal_on_the_last_bar_never_fills(tmp_path, monkeypatch):
    monkeypatch.setattr(_Scripted, "__init__", lambda self: (setattr(self, "buy_at", 9), setattr(self, "sell_at", 99), setattr(self, "n", {}))[0])
    monkeypatch.setitem(STRATEGY_REGISTRY, "scripted", _Scripted)
    idx = pd.bdate_range("2024-01-02", periods=10, tz="UTC")
    _write(tmp_path, "AAA", pd.DataFrame({
        "timestamp": idx, "symbol": "AAA", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6}))
    cfg = BacktestConfig(
        symbols=["AAA"], strategy=StrategyConfig(type="scripted", parameters={}),
        start_date=date(2024, 1, 2), end_date=date(2024, 12, 31), benchmark_symbol=None,
        include_dividends=False, position_sizing="fixed", position_size=10)
    result = _quiet(cfg, str(tmp_path))
    assert result.final_value == pytest.approx(100_000)   # nothing was bought at a price it could not know
    assert result.unfilled_orders == 1


# ---------------------------------------------------------------------------
# Every built-in strategy can exit
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def wave_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("wave")
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", "2024-12-31", tz="UTC")
    t = np.arange(len(idx))
    for s in ("AAPL", "SPY"):
        close = 100 * np.exp(0.0003 * t + 0.25 * np.sin(t / 40) + np.cumsum(rng.normal(0, 0.01, len(idx))))
        _write(d, s, pd.DataFrame({
            "timestamp": idx, "symbol": s, "open": close * 0.998, "high": close * 1.01,
            "low": close * 0.99, "close": close,
            "volume": rng.integers(1_000_000, 50_000_000, len(idx)).astype(float)}))
    return str(d)


@pytest.mark.parametrize("name", sorted(STRATEGY_REGISTRY))
def test_every_strategy_sells_what_it_buys(name, wave_dir):
    cfg = BacktestConfig(
        symbols=["AAPL"], strategy=StrategyConfig(type=name, parameters={}),
        start_date=date(2020, 1, 1), end_date=date(2024, 12, 31), benchmark_symbol=None,
        include_dividends=False, position_sizing="percentage", position_size=20.0)
    msgs = []
    result = _quiet(cfg, wave_dir, msgs)
    sides = [m["side"] for m in msgs if m["type"] == "trade"]
    assert "BUY" in sides and "SELL" in sides
    assert result.total_trades >= 1


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------

def test_folds_do_not_overlap_and_test_follows_train():
    folds = make_folds(date(2020, 1, 1), date(2024, 12, 31), train_days=730, test_days=182)
    assert len(folds) >= 5
    for f in folds:
        assert f["train_end"] < f["test_start"]
        assert (f["test_start"] - f["train_end"]).days == 1
    for a, b in zip(folds, folds[1:]):
        assert a["test_end"] < b["test_start"]
    assert folds[-1]["test_end"] <= date(2024, 12, 31)


def test_anchored_folds_all_start_at_the_beginning():
    folds = make_folds(date(2020, 1, 1), date(2024, 12, 31), 365, 182, anchored=True)
    assert {f["train_start"] for f in folds} == {date(2020, 1, 1)}
    assert folds[-1]["train_end"] > folds[0]["train_end"]


def test_range_too_short_is_an_error(wave_dir):
    cfg = BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="rsi"),
                         start_date=date(2024, 1, 1), end_date=date(2024, 6, 1))
    with pytest.raises(ValueError, match="too short"):
        walk_forward(cfg, {}, data_dir=wave_dir)


def test_chosen_parameters_are_scored_on_unseen_data_only(wave_dir):
    """The runner records every window it is asked to run: tests must never touch train dates."""
    seen = []

    class _M:
        def __init__(self, total_return, sharpe):
            self.total_return, self.sharpe_ratio, self.total_trades = total_return, sharpe, 3

    def fake_runner(cfg, data_dir=None):
        seen.append((cfg.start_date, cfg.end_date, cfg.strategy.parameters["period"]))
        # period 14 looks great in the window it is picked on, and bad afterwards
        return _M(0.1, 2.0) if cfg.strategy.parameters["period"] == 14 else _M(0.0, 0.5)

    # MetricsResult field lookup in walk_forward needs real field names only; the fake supplies them.
    cfg = BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="rsi", parameters={}),
                         start_date=date(2020, 1, 1), end_date=date(2023, 12, 31))
    res = walk_forward(cfg, {"period": [7, 14, 21]}, train_days=365, test_days=182, runner=fake_runner)

    assert all(f.best_parameters == {"period": 14} for f in res.folds)
    folds = make_folds(date(2020, 1, 1), date(2023, 12, 31), 365, 182)
    for f, w in zip(res.folds, folds):
        runs = [s for s in seen if s[0] == w["test_start"]]
        assert len(runs) == 1 and runs[0][2] == 14        # exactly one test run, with the train winner
        assert not any(s[0] == w["test_start"] and s[1] == w["train_end"] for s in seen)
    assert len(seen) == len(res.folds) * 3 + len(res.folds)  # 3 combos on train + 1 on test per fold
    assert res.stitched_test_return == pytest.approx((1.1 ** len(res.folds)) - 1)


def test_walk_forward_end_to_end_on_synthetic_data(wave_dir):
    cfg = BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="moving_average_crossover"),
                         start_date=date(2020, 1, 1), end_date=date(2024, 12, 31),
                         benchmark_symbol=None, include_dividends=False,
                         position_sizing="percentage", position_size=20.0)
    grid = {"short_window": [5, 10], "long_window": [20, 50]}
    with contextlib.redirect_stdout(io.StringIO()):
        res = walk_forward(cfg, grid, data_dir=wave_dir, train_days=730, test_days=182)
    assert len(res.folds) >= 4
    for f in res.folds:
        assert f.best_parameters["short_window"] < f.best_parameters["long_window"]
        assert f.combinations_tried == 4
    assert "Stitched out-of-sample return" in res.summary()


# ---------------------------------------------------------------------------
# Walk-forward: robustness and capabilities
# ---------------------------------------------------------------------------

class _M:
    """The few MetricsResult fields walk_forward reads."""
    def __init__(self, total_return=0.0, sharpe=None, trades=1):
        self.total_return, self.sharpe_ratio, self.total_trades = total_return, sharpe, trades


def _rsi_cfg(start=date(2020, 1, 1), end=date(2023, 12, 31)):
    return BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="rsi", parameters={}),
                          start_date=start, end_date=end)


def test_unknown_grid_key_names_the_valid_keys():
    with pytest.raises(ValueError, match=r"Unknown parameter\(s\) \['lookback'\].*'period'"):
        walk_forward(_rsi_cfg(), {"lookback": [5]}, train_days=365, test_days=182,
                     runner=lambda cfg, data_dir=None: _M(0, 1.0))


def test_grid_over_max_combos_is_refused_before_any_run():
    calls = []
    def runner(cfg, data_dir=None):
        calls.append(cfg)
        return _M(0, 1.0)
    with pytest.raises(ValueError, match="over the limit of 5"):
        walk_forward(_rsi_cfg(), {"period": [5, 6, 7], "oversold": [20, 25]},
                     train_days=365, test_days=182, max_combos=5, runner=runner)
    assert calls == []


def test_a_missing_data_dir_raises_the_data_error_not_a_vague_one(tmp_path):
    cfg = BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="rsi"),
                         start_date=date(2020, 1, 1), end_date=date(2023, 12, 31),
                         benchmark_symbol=None, include_dividends=False)
    with pytest.raises(Exception) as exc:
        walk_forward(cfg, {"period": [7, 14]}, data_dir=str(tmp_path), train_days=365, test_days=182)
    assert "no parameter combination could be run" not in str(exc.value)


def test_nothing_scorable_is_its_own_error():
    with pytest.raises(ValueError, match="none produced a scorable 'sharpe_ratio'"):
        walk_forward(_rsi_cfg(), {"period": [7, 14]}, train_days=365, test_days=182,
                     runner=lambda cfg, data_dir=None: _M(0.0, None))


def test_combinations_the_strategy_rejects_are_skipped_not_fatal():
    cfg = BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="moving_average_crossover"),
                         start_date=date(2020, 1, 1), end_date=date(2023, 12, 31))
    res = walk_forward(cfg, {"short_window": [5, 30], "long_window": [20]},
                       train_days=365, test_days=182, runner=lambda c, data_dir=None: _M(0.01, 1.0))
    assert res.folds
    for f in res.folds:
        assert f.combinations_tried == 2 and f.combinations_ran == 1   # 30 >= 20 is rejected
        assert f.best_parameters == {"short_window": 5, "long_window": 20}


def test_every_combination_rejected_is_an_error():
    cfg = BacktestConfig(symbols=["AAPL"], strategy=StrategyConfig(type="moving_average_crossover"),
                         start_date=date(2020, 1, 1), end_date=date(2023, 12, 31))
    with pytest.raises(ValueError, match="no parameter combination could be run"):
        walk_forward(cfg, {"short_window": [30], "long_window": [20]}, train_days=365,
                     test_days=182, runner=lambda c, data_dir=None: _M(0.0, 1.0))


def test_embargo_leaves_a_gap_between_train_and_test():
    plain = make_folds(date(2020, 1, 1), date(2024, 12, 31), 365, 182)
    gapped = make_folds(date(2020, 1, 1), date(2024, 12, 31), 365, 182, embargo_days=5)
    for f in gapped:
        assert (f["test_start"] - f["train_end"]).days == 6        # 5 empty days between them
        assert (f["train_end"] - f["train_start"]).days + 1 == 365
    assert all((f["test_start"] - f["train_end"]).days == 1 for f in plain)
    with pytest.raises(ValueError):
        make_folds(date(2020, 1, 1), date(2024, 12, 31), 365, 182, embargo_days=-1)


def test_quiet_hides_runner_output(capsys):
    def noisy(cfg, data_dir=None):
        print("ENGINE BANNER")
        return _M(0.01, 1.0)
    walk_forward(_rsi_cfg(), {"period": [7]}, train_days=365, test_days=182, runner=noisy)
    assert "ENGINE BANNER" not in capsys.readouterr().out
    walk_forward(_rsi_cfg(), {"period": [7]}, train_days=365, test_days=182, quiet=False, runner=noisy)
    assert "ENGINE BANNER" in capsys.readouterr().out


def test_progress_fires_once_per_combo_plus_once_per_fold_in_order():
    events = []
    res = walk_forward(_rsi_cfg(), {"period": [7, 14, 21]}, train_days=365, test_days=182,
                       on_progress=events.append, runner=lambda c, data_dir=None: _M(0.01, 1.0))
    n = len(res.folds)
    assert len(events) == n * 3 + n
    first_fold = events[:4]
    assert [(e["phase"], e["combo"]) for e in first_fold] == [("train", 1), ("train", 2), ("train", 3), ("test", 1)]
    assert all(e["total_folds"] == n and e["fold"] == 1 for e in first_fold)
    assert [e["fold"] for e in events] == sorted(e["fold"] for e in events)


def test_a_preset_shutdown_event_cancels_before_any_run():
    calls = []
    stop = threading.Event()
    stop.set()
    with pytest.raises(WalkForwardCancelled):
        walk_forward(_rsi_cfg(), {"period": [7]}, train_days=365, test_days=182, shutdown_event=stop,
                     runner=lambda c, data_dir=None: calls.append(c) or _M(0, 1.0))
    assert calls == []


def test_top_combinations_orders_by_mean_objective():
    def runner(cfg, data_dir=None):
        period = cfg.strategy.parameters["period"]
        # train: bigger period scores higher; test: scores lower than train
        return _M(0.01, {7: 1.0, 14: 2.0, 21: 3.0}[period])
    res = walk_forward(_rsi_cfg(), {"period": [7, 14, 21]}, train_days=365, test_days=182, runner=runner)
    by_train = res.top_combinations(2, key="mean_train")
    assert [r["parameters"] for r in by_train] == [{"period": 21}, {"period": 14}]
    by_test = res.top_combinations(5)               # only the chosen combination is ever tested
    assert [r["parameters"] for r in by_test] == [{"period": 21}]
    assert by_test[0]["folds_chosen"] == len(res.folds)


def test_warnings_and_unused_tail_for_a_short_range():
    res = walk_forward(_rsi_cfg(date(2020, 1, 1), date(2021, 12, 31)), {"period": [7]},
                       train_days=365, test_days=250, runner=lambda c, data_dir=None: _M(0.01, 1.0))
    assert len(res.folds) < 3
    assert any("Only" in w for w in res.warnings)
    assert res.unused_tail_days == (date(2021, 12, 31) - res.folds[-1].test_end).days
    assert res.unused_tail_days > 0


def test_summary_cautions_about_large_grids():
    res = walk_forward(_rsi_cfg(), {"period": list(range(5, 65))}, train_days=365, test_days=182,
                       runner=lambda c, data_dir=None: _M(0.01, 1.0))
    assert res.combos_per_fold == 60
    assert "Caution" in res.summary()
