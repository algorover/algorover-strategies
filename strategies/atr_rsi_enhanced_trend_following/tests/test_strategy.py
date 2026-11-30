from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from strategies.atr_rsi_enhanced_trend_following.strategy import AtrTrailingStop
from strategies.atr_rsi_enhanced_trend_following.strategy import WilderAtr
from strategies.atr_rsi_enhanced_trend_following.strategy import entry_signal
from strategies.atr_rsi_enhanced_trend_following.strategy import exit_signal
from strategies.atr_rsi_enhanced_trend_following.strategy import source_price


class SourceIndicatorTest(unittest.TestCase):
    def test_atr_seeds_with_simple_average_then_uses_wilder_update(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertFalse(indicator.initialized)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_trailing_stop_matches_each_source_branch(self) -> None:
        indicator = AtrTrailingStop(multiplier=1.0, atr_period=1)
        indicator.update(high=11.0, low=9.0, close=10.0, source=10.0)
        self.assertEqual(indicator.value, 8.0)
        indicator.update(high=13.0, low=10.0, close=12.0, source=12.0)
        self.assertEqual(indicator.value, 9.0)
        indicator.update(high=9.0, low=7.0, close=8.0, source=8.0)
        self.assertEqual(indicator.value, 13.0)
        indicator.update(high=7.0, low=5.0, close=6.0, source=6.0)
        self.assertEqual(indicator.value, 9.0)

    def test_optional_source_is_same_timeframe_ohlc4(self) -> None:
        values = {"open_price": 8.0, "high": 12.0, "low": 6.0, "close": 10.0}
        self.assertEqual(source_price(**values, use_ohlc4=False), 10.0)
        self.assertEqual(source_price(**values, use_ohlc4=True), 9.0)


class SourceLifecycleTest(unittest.TestCase):
    def test_entry_requires_cross_and_strict_rsi_direction_filter(self) -> None:
        base = {
            "previous_source": 99.0,
            "previous_stop": 100.0,
            "source": 101.0,
            "stop": 100.0,
        }
        self.assertEqual(entry_signal(**base, rsi=50.1), 1)
        self.assertEqual(entry_signal(**base, rsi=50.0), 0)
        short = {
            "previous_source": 101.0,
            "previous_stop": 100.0,
            "source": 99.0,
            "stop": 100.0,
        }
        self.assertEqual(entry_signal(**short, rsi=49.9), -1)
        self.assertEqual(entry_signal(**short, rsi=50.0), 0)

    def test_entry_does_not_repeat_without_a_new_cross(self) -> None:
        self.assertEqual(
            entry_signal(
                previous_source=101.0,
                previous_stop=100.0,
                source=102.0,
                stop=101.0,
                rsi=60.0,
            ),
            0,
        )

    def test_fixed_targets_exit_both_long_and_short_positions(self) -> None:
        self.assertTrue(exit_signal(side=1, source=100.2, upper_target=100.2, lower_target=99.8))
        self.assertTrue(exit_signal(side=1, source=99.8, upper_target=100.2, lower_target=99.8))
        self.assertTrue(exit_signal(side=-1, source=99.8, upper_target=100.2, lower_target=99.8))
        self.assertTrue(exit_signal(side=-1, source=100.2, upper_target=100.2, lower_target=99.8))
        self.assertFalse(exit_signal(side=1, source=100.0, upper_target=100.2, lower_target=99.8))



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
