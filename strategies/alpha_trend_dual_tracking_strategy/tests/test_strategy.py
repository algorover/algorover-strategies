from __future__ import annotations

from pathlib import Path

import unittest

from algorover_backtest_core.discovery import resolve_strategy
from strategies.alpha_trend_dual_tracking_strategy import AlphaTrendDualTrackingConfig
from strategies.alpha_trend_dual_tracking_strategy import AlphaTrendDualTrackingStrategy
from strategies.alpha_trend_dual_tracking_strategy.strategy import AlphaTrendSignalState
from strategies.alpha_trend_dual_tracking_strategy.strategy import MoneyFlowIndex
from strategies.alpha_trend_dual_tracking_strategy.strategy import SimpleAtr
from strategies.alpha_trend_dual_tracking_strategy.strategy import alpha_trend_value


class SourceIndicatorTest(unittest.TestCase):
    def test_atr_uses_simple_average_of_true_range(self) -> None:
        indicator = SimpleAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)

    def test_mfi_uses_configured_period(self) -> None:
        indicator = MoneyFlowIndex(period=3)
        indicator.update(10.0, 2.0)
        indicator.update(12.0, 2.0)
        indicator.update(9.0, 2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 24.0 / 18.0))

    def test_recursive_channel_moves_only_in_active_direction(self) -> None:
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=True, up_trend=99.0, down_trend=110.0), 100.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=True, up_trend=101.0, down_trend=110.0), 101.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=False, up_trend=90.0, down_trend=99.0), 99.0)


class SourceSignalTest(unittest.TestCase):
    def test_first_crosses_only_establish_barssince_history(self) -> None:
        state = AlphaTrendSignalState()
        outputs = [state.update(value) for value in [3.0, 2.0, 1.0, 2.0, 3.0, 2.0]]
        self.assertEqual(outputs, [0, 0, 0, 0, 0, 0])

    def test_newer_sell_then_buy_opens_long(self) -> None:
        state = AlphaTrendSignalState()
        outputs = [state.update(value) for value in [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]]
        self.assertEqual(outputs[-1], 1)

    def test_newer_buy_then_sell_opens_short(self) -> None:
        state = AlphaTrendSignalState()
        outputs = [state.update(value) for value in [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]]
        self.assertEqual(outputs[-1], -1)

    def test_show_signals_false_disables_entry_only(self) -> None:
        state = AlphaTrendSignalState()
        values = [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]
        outputs = [state.update(value, show_signals=False) for value in values]
        self.assertEqual(outputs, [0] * len(values))


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.alpha_trend_dual_tracking_strategy as package

        self.assertEqual(
            package.__all__,
            ["AlphaTrendDualTrackingConfig", "AlphaTrendDualTrackingStrategy"],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("alpha_trend_dual_tracking_strategy", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.config_cls, AlphaTrendDualTrackingConfig)
        self.assertIs(descriptor.strategy_cls, AlphaTrendDualTrackingStrategy)


if __name__ == "__main__":
    unittest.main()
