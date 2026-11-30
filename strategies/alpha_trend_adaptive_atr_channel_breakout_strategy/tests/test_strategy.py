from __future__ import annotations

from pathlib import Path

import unittest

from algorover_backtest_core.discovery import resolve_strategy
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy import AlphaTrendAdaptiveAtrChannelBreakoutConfig
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy import AlphaTrendAdaptiveAtrChannelBreakoutStrategy
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy.strategy import MoneyFlowIndex
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy.strategy import SimpleAtr
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy.strategy import WilderRsi
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy.strategy import alpha_trend_signal
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy.strategy import alpha_trend_value
from strategies.alpha_trend_adaptive_atr_channel_breakout_strategy.strategy import source_price


class SourceIndicatorTest(unittest.TestCase):
    def test_atr_uses_simple_average_of_true_range(self) -> None:
        indicator = SimpleAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertFalse(indicator.initialized)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)

    def test_mfi_uses_positive_and_negative_typical_price_flows(self) -> None:
        indicator = MoneyFlowIndex(period=3)
        indicator.update(10.0, 2.0)
        indicator.update(12.0, 2.0)
        indicator.update(9.0, 2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 24.0 / 18.0))
        indicator.update(11.0, 2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 46.0 / 18.0))

    def test_rsi_uses_wilder_smoothing_for_no_volume_mode(self) -> None:
        indicator = WilderRsi(period=2)
        indicator.update(10.0)
        indicator.update(12.0)
        indicator.update(11.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / 3.0)
        indicator.update(13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / 7.0)

    def test_all_source_choices_match_pine_formulas(self) -> None:
        values = {"open_price": 8.0, "high": 12.0, "low": 6.0, "close": 10.0}
        expected = {
            "close": 10.0,
            "high": 12.0,
            "low": 6.0,
            "open": 8.0,
            "hl2": 9.0,
            "hlc3": 28.0 / 3.0,
            "hlcc4": 9.5,
            "ohlc4": 9.0,
        }
        for source, result in expected.items():
            with self.subTest(source=source):
                self.assertAlmostEqual(source_price(source=source, **values), result)


class SourceSignalTest(unittest.TestCase):
    def test_recursive_channel_trails_only_in_active_direction(self) -> None:
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=True, up_trend=99.0, down_trend=110.0), 100.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=True, up_trend=101.0, down_trend=110.0), 101.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=False, up_trend=90.0, down_trend=101.0), 100.0)
        self.assertEqual(alpha_trend_value(previous=100.0, bullish=False, up_trend=90.0, down_trend=99.0), 99.0)

    def test_signal_crosses_alpha_value_from_two_bars_earlier(self) -> None:
        self.assertEqual(alpha_trend_signal([10.0, 9.0, 9.0], 11.0), 1)
        self.assertEqual(alpha_trend_signal([9.0, 10.0, 10.0], 8.0), -1)
        self.assertEqual(alpha_trend_signal([8.0, 9.0, 10.0], 11.0), 0)
        self.assertEqual(alpha_trend_signal([10.0, 9.0], 11.0), 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.alpha_trend_adaptive_atr_channel_breakout_strategy as package

        self.assertEqual(
            package.__all__,
            [
                "AlphaTrendAdaptiveAtrChannelBreakoutConfig",
                "AlphaTrendAdaptiveAtrChannelBreakoutStrategy",
            ],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("alpha_trend_adaptive_atr_channel_breakout_strategy", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.config_cls, AlphaTrendAdaptiveAtrChannelBreakoutConfig)
        self.assertIs(descriptor.strategy_cls, AlphaTrendAdaptiveAtrChannelBreakoutStrategy)


if __name__ == "__main__":
    unittest.main()
