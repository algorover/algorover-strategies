from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from strategies.atr_smoothed import AtrSmoothedConfig
from strategies.atr_smoothed import AtrSmoothedStrategy
from strategies.atr_smoothed.strategy import AtrTrailingStop
from strategies.atr_smoothed.strategy import WilderAtr
from strategies.atr_smoothed.strategy import next_source_side


class AtrCalculationTest(unittest.TestCase):
    def test_atr_seeds_with_simple_average_then_uses_wilder_update(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertFalse(indicator.initialized)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_trailing_stop_matches_all_source_branches(self) -> None:
        indicator = AtrTrailingStop(multiplier=1.0, atr_period=1)
        indicator.update(high=11.0, low=9.0, close=10.0)
        self.assertEqual(indicator.value, 8.0)
        indicator.update(high=13.0, low=10.0, close=12.0)
        self.assertEqual(indicator.value, 9.0)
        indicator.update(high=9.0, low=7.0, close=8.0)
        self.assertEqual(indicator.value, 13.0)
        indicator.update(high=7.0, low=5.0, close=6.0)
        self.assertEqual(indicator.value, 9.0)


class SignalLifecycleTest(unittest.TestCase):
    def test_crosses_use_the_previous_trailing_stop(self) -> None:
        self.assertEqual(
            next_source_side(
                previous_close=99.0,
                previous_stop=100.0,
                close=101.0,
                current_side=0,
            ),
            1,
        )
        self.assertEqual(
            next_source_side(
                previous_close=101.0,
                previous_stop=100.0,
                close=99.0,
                current_side=1,
            ),
            -1,
        )

    def test_side_persists_without_a_strict_cross(self) -> None:
        self.assertEqual(
            next_source_side(
                previous_close=101.0,
                previous_stop=100.0,
                close=102.0,
                current_side=1,
            ),
            1,
        )
        self.assertEqual(
            next_source_side(
                previous_close=100.0,
                previous_stop=100.0,
                close=99.0,
                current_side=1,
            ),
            1,
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(AtrSmoothedConfig, object))
        self.assertTrue(issubclass(AtrSmoothedStrategy, object))
        import strategies.atr_smoothed as package

        self.assertEqual(package.__all__, ["AtrSmoothedConfig", "AtrSmoothedStrategy"])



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
