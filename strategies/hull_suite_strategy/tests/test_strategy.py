from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.hull_suite_strategy import HullSuiteStrategy
from strategies.hull_suite_strategy import HullSuiteStrategyConfig
from strategies.hull_suite_strategy.strategy import HullSuiteSignal
from strategies.hull_suite_strategy.strategy import exponential_moving_average
from strategies.hull_suite_strategy.strategy import hull_average
from strategies.hull_suite_strategy.strategy import select_source
from strategies.hull_suite_strategy.strategy import weighted_moving_average


class AverageTest(unittest.TestCase):
    def test_weighted_average_gives_newest_value_the_greatest_weight(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_exponential_average_uses_simple_average_seed(self) -> None:
        self.assertIsNone(exponential_moving_average([1.0, 2.0], 3))
        self.assertAlmostEqual(exponential_moving_average([1.0, 2.0, 3.0, 5.0], 3), 3.5)

    def test_all_modes_preserve_constant_input(self) -> None:
        values = [7.0] * 120
        for mode in ("Hma", "Thma", "Ehma"):
            with self.subTest(mode=mode):
                self.assertAlmostEqual(hull_average(values, 55, mode), 7.0)


class SignalTest(unittest.TestCase):
    def test_rising_and_falling_sources_follow_original_direction(self) -> None:
        rising = HullSuiteSignal(length=9, mode="Hma")
        rising_signals = [rising.update(float(value)) for value in range(40)]
        self.assertEqual(next(signal for signal in rising_signals if signal is not None), "LONG")

        falling = HullSuiteSignal(length=9, mode="Hma")
        falling_signals = [falling.update(float(value)) for value in range(40, 0, -1)]
        self.assertEqual(next(signal for signal in falling_signals if signal is not None), "SHORT")

    def test_equal_two_bar_hull_values_emit_no_signal(self) -> None:
        signal = HullSuiteSignal(length=9, mode="Hma")
        self.assertTrue(all(signal.update(10.0) is None for _ in range(40)))

    def test_rejects_an_unknown_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported Hull mode"):
            HullSuiteSignal(length=55, mode="Unknown")


class SourceAndPackageTest(unittest.TestCase):
    def test_source_variants_match_pine_definitions(self) -> None:
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "hl2"), 3.5)
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "hlcc4"), 3.75)
        self.assertEqual(select_source(1.0, 5.0, 2.0, 4.0, "ohlc4"), 3.0)

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.hull_suite_strategy as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {HullSuiteStrategyConfig})
        self.assertEqual(strategy_types, {HullSuiteStrategy})


if __name__ == "__main__":
    unittest.main()
