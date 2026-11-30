from __future__ import annotations

from pathlib import Path

import inspect
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.chande_kroll_stop_fmz_362031 as package
from strategies.chande_kroll_stop_fmz_362031.strategy import ChandeKrollIndicator
from strategies.chande_kroll_stop_fmz_362031.strategy import EntrySignals
from strategies.chande_kroll_stop_fmz_362031.strategy import IndicatorState
from strategies.chande_kroll_stop_fmz_362031.strategy import PineRma
from strategies.chande_kroll_stop_fmz_362031.strategy import evaluate_signals
from strategies.chande_kroll_stop_fmz_362031.strategy import next_position_side


class IndicatorTest(unittest.TestCase):
    def test_rma_uses_sma_seed_and_wilder_updates(self) -> None:
        indicator = PineRma(3)
        indicator.update(3.0)
        indicator.update(6.0)
        self.assertIsNone(indicator.value)
        indicator.update(9.0)
        self.assertEqual(indicator.value, 6.0)
        indicator.update(12.0)
        self.assertEqual(indicator.value, 8.0)

    def test_stop_windows_follow_both_source_stages(self) -> None:
        indicator = ChandeKrollIndicator(2, 1.0, 2, 2, 2)
        self.assertIsNone(indicator.update(10.0, 8.0, 9.0).stop_long)
        self.assertIsNone(indicator.update(12.0, 9.0, 11.0).stop_long)
        state = indicator.update(13.0, 10.0, 12.0)
        self.assertAlmostEqual(state.stop_short or 0.0, 10.25)
        self.assertAlmostEqual(state.stop_long or 0.0, 10.5)

    def test_adx_becomes_ready_after_both_rma_stages(self) -> None:
        indicator = ChandeKrollIndicator(2, 1.0, 2, 2, 2)
        states = [
            indicator.update(10.0, 8.0, 9.0),
            indicator.update(11.0, 9.0, 10.0),
            indicator.update(12.0, 10.0, 11.0),
            indicator.update(13.0, 11.0, 12.0),
        ]
        self.assertIsNone(states[2].adx)
        self.assertEqual(states[3].adx, 100.0)


class SignalTest(unittest.TestCase):
    def test_long_signal_preserves_source_crossunder_direction(self) -> None:
        previous = IndicatorState(11.0, 11.0, 12.0, 30.0)
        current = IndicatorState(9.0, 10.0, 12.0, 30.0)
        self.assertEqual(evaluate_signals(previous, current, 20.0), EntrySignals(True, False))

    def test_short_signal_preserves_source_crossover_direction(self) -> None:
        previous = IndicatorState(12.0, 10.0, 12.0, 30.0)
        current = IndicatorState(14.0, 10.0, 13.0, 30.0)
        self.assertEqual(evaluate_signals(previous, current, 20.0), EntrySignals(False, True))

    def test_adx_threshold_is_strict(self) -> None:
        previous = IndicatorState(11.0, 11.0, 12.0, 30.0)
        current = IndicatorState(9.0, 10.0, 12.0, 20.0)
        self.assertEqual(evaluate_signals(previous, current, 20.0), EntrySignals(False, False))

    def test_second_source_entry_wins_when_both_fire(self) -> None:
        self.assertEqual(next_position_side(0, EntrySignals(True, True)), -1)
        self.assertEqual(next_position_side(-1, EntrySignals(True, False)), 1)
        self.assertEqual(next_position_side(1, EntrySignals(False, False)), 1)


class PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if inspect.isclass(item) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if inspect.isclass(item) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("chande_kroll_stop_fmz_362031", strategies_root=Path(__file__).parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "ChandeKrollStopStrategy")
        self.assertEqual(resolved.config_cls.__name__, "ChandeKrollStopConfig")


if __name__ == "__main__":
    unittest.main()
