from __future__ import annotations

from pathlib import Path

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_intelligent_trend_tracking import __all__
from strategies.adx_intelligent_trend_tracking.strategy import AdxIntelligentTrendTrackingStrategy
from strategies.adx_intelligent_trend_tracking.strategy import AdxIntelligentTrendTrackingStrategyConfig
from strategies.adx_intelligent_trend_tracking.strategy import BreakoutBox
from strategies.adx_intelligent_trend_tracking.strategy import SourceAdx
from strategies.adx_intelligent_trend_tracking.strategy import exit_triggered
from strategies.adx_intelligent_trend_tracking.strategy import protection_prices


class SourceAdxTest(unittest.TestCase):
    def test_constant_direction_reaches_full_adx_after_both_rma_seeds(self) -> None:
        indicator = SourceAdx(directional_length=2, smoothing_length=2)

        values = [
            indicator.update(10.0, 9.0, 9.5),
            indicator.update(11.0, 10.0, 10.5),
            indicator.update(12.0, 11.0, 11.5),
            indicator.update(13.0, 12.0, 12.5),
        ]

        self.assertEqual(values, [None, None, None, 100.0])

    def test_reset_requires_a_new_warmup(self) -> None:
        indicator = SourceAdx(directional_length=1, smoothing_length=1)
        indicator.update(10.0, 9.0, 9.5)
        self.assertEqual(indicator.update(11.0, 10.0, 10.5), 100.0)

        indicator.reset()

        self.assertIsNone(indicator.update(10.0, 9.0, 9.5))


class BreakoutBoxTest(unittest.TestCase):
    def test_box_excludes_current_bar_and_detects_upper_cross(self) -> None:
        box = BreakoutBox(lookback=2)
        self.assertEqual(box.update(10.0, 5.0, 9.0), (False, False, None))
        self.assertEqual(box.update(11.0, 6.0, 10.0), (False, False, None))
        self.assertEqual(box.update(11.0, 6.0, 10.0), (False, False, 6.0))
        self.assertEqual(box.update(12.0, 7.0, 12.0), (True, False, 5.0))

    def test_cross_matches_pine_in_both_directions(self) -> None:
        box = BreakoutBox(lookback=2)
        box.update(10.0, 5.0, 11.0)
        box.update(10.0, 5.0, 11.0)
        box.update(10.0, 5.0, 11.0)
        self.assertEqual(box.update(10.0, 5.0, 9.0), (True, False, 5.0))


class ExitTest(unittest.TestCase):
    def test_protection_prices_use_actual_entry_and_frozen_width(self) -> None:
        self.assertEqual(protection_prices(1, 100.0, 10.0, 1.0, 0.5), (110.0, 95.0))
        self.assertEqual(protection_prices(-1, 100.0, 10.0, 1.0, 0.5), (90.0, 105.0))

    def test_long_stop_and_target_use_frozen_box_width(self) -> None:
        self.assertTrue(exit_triggered(1, 101.0, 94.0, 100.0, 10.0, 1.0, 0.5))
        self.assertTrue(exit_triggered(1, 111.0, 99.0, 100.0, 10.0, 1.0, 0.5))
        self.assertFalse(exit_triggered(1, 109.0, 96.0, 100.0, 10.0, 1.0, 0.5))

    def test_short_stop_and_target_are_mirrored(self) -> None:
        self.assertTrue(exit_triggered(-1, 106.0, 99.0, 100.0, 10.0, 1.0, 0.5))
        self.assertTrue(exit_triggered(-1, 101.0, 89.0, 100.0, 10.0, 1.0, 0.5))
        self.assertFalse(exit_triggered(-1, 104.0, 91.0, 100.0, 10.0, 1.0, 0.5))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            AdxIntelligentTrendTrackingStrategy,
            AdxIntelligentTrendTrackingStrategyConfig,
        ]
        self.assertEqual(
            __all__,
            [
                "AdxIntelligentTrendTrackingStrategy",
                "AdxIntelligentTrendTrackingStrategyConfig",
            ],
        )
        self.assertEqual(sum(issubclass(item, StrategyConfig) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("adx_intelligent_trend_tracking", strategies_root=Path(__file__).parents[2])

        self.assertIs(resolved.strategy_cls, AdxIntelligentTrendTrackingStrategy)
        self.assertIs(resolved.config_cls, AdxIntelligentTrendTrackingStrategyConfig)


if __name__ == "__main__":
    unittest.main()
