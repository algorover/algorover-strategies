from __future__ import annotations

from pathlib import Path

import unittest

from algorover_backtest_core.discovery import resolve_strategy
from strategies.alpha_trend_use_mfi import AlphaTrendUseMfiConfig
from strategies.alpha_trend_use_mfi import AlphaTrendUseMfiStrategy
from strategies.alpha_trend_use_mfi.strategy import MoneyFlowIndex
from strategies.alpha_trend_use_mfi.strategy import SimpleAtr
from strategies.alpha_trend_use_mfi.strategy import alpha_trend_signal
from strategies.alpha_trend_use_mfi.strategy import alpha_trend_value


class SourceIndicatorTest(unittest.TestCase):
    def test_atr_uses_simple_average_of_true_range(self) -> None:
        indicator = SimpleAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertFalse(indicator.initialized)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)

    def test_mfi_uses_fixed_typical_price_money_flows(self) -> None:
        indicator = MoneyFlowIndex(period=3)
        indicator.update(10.0, 2.0)
        indicator.update(12.0, 2.0)
        indicator.update(9.0, 2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 24.0 / 18.0))
        indicator.update(11.0, 2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 46.0 / 18.0))


class SourceSignalTest(unittest.TestCase):
    def test_recursive_channel_moves_only_in_active_direction(self) -> None:
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=True, up_trend=99.0, down_trend=110.0), 100.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=True, up_trend=101.0, down_trend=110.0), 101.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=False, up_trend=90.0, down_trend=101.0), 100.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=False, up_trend=90.0, down_trend=99.0), 99.0)

    def test_low_crossover_opens_long(self) -> None:
        signal = alpha_trend_signal(
            previous_low=99.0,
            previous_high=103.0,
            previous_alpha=100.0,
            low=102.0,
            high=104.0,
            alpha=101.0,
        )
        self.assertEqual(signal, 1)

    def test_high_crossunder_opens_short(self) -> None:
        signal = alpha_trend_signal(
            previous_low=98.0,
            previous_high=103.0,
            previous_alpha=100.0,
            low=95.0,
            high=97.0,
            alpha=99.0,
        )
        self.assertEqual(signal, -1)

    def test_long_condition_has_source_if_branch_priority(self) -> None:
        signal = alpha_trend_signal(
            previous_low=99.0,
            previous_high=101.0,
            previous_alpha=100.0,
            low=102.0,
            high=98.0,
            alpha=100.0,
        )
        self.assertEqual(signal, 1)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.alpha_trend_use_mfi as package

        self.assertEqual(
            package.__all__,
            ["AlphaTrendUseMfiConfig", "AlphaTrendUseMfiStrategy"],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("alpha_trend_use_mfi", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.config_cls, AlphaTrendUseMfiConfig)
        self.assertIs(descriptor.strategy_cls, AlphaTrendUseMfiStrategy)


if __name__ == "__main__":
    unittest.main()
