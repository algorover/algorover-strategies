from __future__ import annotations

from pathlib import Path

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.andrew_abraham_trend_tracking import AndrewAbrahamTrendTracking
from strategies.andrew_abraham_trend_tracking import AndrewAbrahamTrendTrackingConfig
from strategies.andrew_abraham_trend_tracking.strategy import TrendTracker
from strategies.andrew_abraham_trend_tracking.strategy import weighted_moving_average


class WeightedMovingAverageTest(unittest.TestCase):
    def test_weights_the_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average((1.0, 2.0, 4.0)), 17.0 / 6.0)


class TrendTrackerTest(unittest.TestCase):
    def test_uses_prior_bars_for_channel_and_enters_long(self) -> None:
        tracker = TrendTracker(length=3, multiplier=1.0)
        tracker.update(10.0, 8.0, 9.0)
        tracker.update(11.0, 9.0, 10.0)
        tracker.update(12.0, 10.0, 11.0)

        signal = tracker.update(14.0, 12.0, 13.0)

        self.assertEqual(signal, 1)
        self.assertAlmostEqual(tracker.reference, 10.0)

    def test_updates_reference_and_reverses_to_short(self) -> None:
        tracker = TrendTracker(length=3, multiplier=1.0)
        tracker.update(10.0, 8.0, 9.0)
        tracker.update(11.0, 9.0, 10.0)
        tracker.update(12.0, 10.0, 11.0)
        tracker.update(14.0, 12.0, 13.0)

        signal = tracker.update(8.0, 6.0, 7.0)

        self.assertEqual(signal, -1)
        self.assertAlmostEqual(tracker.reference, 11.5)

    def test_reverse_option_only_flips_the_final_signal(self) -> None:
        tracker = TrendTracker(length=1, multiplier=1.0, reverse=True)
        tracker.update(10.0, 8.0, 9.0)

        self.assertEqual(tracker.update(12.0, 10.0, 11.0), -1)

    def test_reset_clears_recursive_and_rolling_state(self) -> None:
        tracker = TrendTracker(length=1, multiplier=1.0)
        tracker.update(10.0, 8.0, 9.0)
        tracker.update(12.0, 10.0, 11.0)

        tracker.reset()

        self.assertFalse(tracker.initialized)
        self.assertEqual(tracker.reference, 0.0)
        self.assertEqual(tracker.position, 0)


class PackageContractTest(unittest.TestCase):
    def test_exports_one_config_and_one_strategy_subclass(self) -> None:
        import strategies.andrew_abraham_trend_tracking as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [AndrewAbrahamTrendTrackingConfig])
        self.assertEqual(concrete_strategies, [AndrewAbrahamTrendTracking])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("andrew_abraham_trend_tracking", strategies_root=Path(__file__).parents[2])

        self.assertIs(resolved.strategy_cls, AndrewAbrahamTrendTracking)
        self.assertIs(resolved.config_cls, AndrewAbrahamTrendTrackingConfig)


if __name__ == "__main__":
    unittest.main()
