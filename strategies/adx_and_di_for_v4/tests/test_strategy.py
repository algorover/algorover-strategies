from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.adx_and_di_for_v4 import __all__
from strategies.adx_and_di_for_v4.strategy import AdxAndDiForV4Strategy
from strategies.adx_and_di_for_v4.strategy import AdxAndDiForV4StrategyConfig
from strategies.adx_and_di_for_v4.strategy import SourceDirectionalIndex
from strategies.adx_and_di_for_v4.strategy import source_signal


class SourceDirectionalIndexTest(unittest.TestCase):
    def test_first_bar_uses_zero_valued_pine_history(self) -> None:
        indicator = SourceDirectionalIndex(length=14)

        indicator.update(high=110.0, low=90.0, close=100.0)

        self.assertEqual(indicator.plus_di, 100.0)
        self.assertEqual(indicator.minus_di, 0.0)
        self.assertIsNone(indicator.adx)

    def test_recursive_smoothing_matches_source_formula(self) -> None:
        indicator = SourceDirectionalIndex(length=2)
        indicator.update(high=10.0, low=8.0, close=9.0)
        indicator.update(high=9.0, low=6.0, close=7.0)

        self.assertAlmostEqual(indicator.plus_di or 0.0, 62.5)
        self.assertAlmostEqual(indicator.minus_di or 0.0, 25.0)
        self.assertAlmostEqual(indicator.adx or 0.0, 71.42857142857143)

    def test_reset_restores_first_bar_behavior(self) -> None:
        indicator = SourceDirectionalIndex(length=2)
        indicator.update(high=10.0, low=8.0, close=9.0)
        indicator.reset()
        indicator.update(high=10.0, low=8.0, close=9.0)

        self.assertEqual(indicator.plus_di, 100.0)
        self.assertEqual(indicator.minus_di, 0.0)
        self.assertIsNone(indicator.adx)


class SourceSignalTest(unittest.TestCase):
    def test_plus_di_selects_long(self) -> None:
        self.assertEqual(source_signal(plus_di=25.0, minus_di=10.0), 1)

    def test_minus_di_selects_short(self) -> None:
        self.assertEqual(source_signal(plus_di=10.0, minus_di=25.0), -1)

    def test_equal_di_does_not_create_an_entry(self) -> None:
        self.assertEqual(source_signal(plus_di=10.0, minus_di=10.0), 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            AdxAndDiForV4Strategy,
            AdxAndDiForV4StrategyConfig,
        ]

        self.assertEqual(
            __all__,
            ["AdxAndDiForV4Strategy", "AdxAndDiForV4StrategyConfig"],
        )
        self.assertEqual(
            sum(issubclass(item, StrategyConfig) for item in exported),
            1,
        )
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)


if __name__ == "__main__":
    unittest.main()
