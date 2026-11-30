from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.cm_sling_shot_system import __all__
from strategies.cm_sling_shot_system.strategy import CmSlingShotSystem
from strategies.cm_sling_shot_system.strategy import CmSlingShotSystemConfig
from strategies.cm_sling_shot_system.strategy import sling_shot_signal


class SignalTest(unittest.TestCase):
    def test_upward_cross_in_uptrend_preserves_source_short_direction(self) -> None:
        self.assertEqual(sling_shot_signal(99.0, 101.0, 100.0, 98.0), "SHORT")

    def test_downward_cross_in_downtrend_preserves_source_long_direction(self) -> None:
        self.assertEqual(sling_shot_signal(101.0, 99.0, 100.0, 102.0), "LONG")

    def test_trend_and_strict_cross_conditions_are_required(self) -> None:
        self.assertIsNone(sling_shot_signal(99.0, 101.0, 100.0, 100.0))
        self.assertIsNone(sling_shot_signal(100.0, 101.0, 100.0, 98.0))
        self.assertIsNone(sling_shot_signal(99.0, 100.0, 100.0, 98.0))


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["CmSlingShotSystem", "CmSlingShotSystemConfig"])
        self.assertTrue(issubclass(CmSlingShotSystemConfig, StrategyConfig))
        self.assertTrue(issubclass(CmSlingShotSystem, Strategy))


if __name__ == "__main__":
    unittest.main()
