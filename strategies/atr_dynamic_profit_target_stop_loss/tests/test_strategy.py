from __future__ import annotations

from pathlib import Path

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from strategies.atr_dynamic_profit_target_stop_loss import __all__
from strategies.atr_dynamic_profit_target_stop_loss.strategy import VolatilityStop
from strategies.atr_dynamic_profit_target_stop_loss.strategy import WilderAtr
from strategies.atr_dynamic_profit_target_stop_loss.strategy import target_order_quantity
from strategies.atr_dynamic_profit_target_stop_loss.strategy import target_side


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

    def test_volatility_stop_trails_then_reverses(self) -> None:
        indicator = VolatilityStop(length=2, multiplier=1.0)
        indicator.update(high=11.0, low=9.0, close=10.0)
        self.assertIsNone(indicator.value)
        indicator.update(high=13.0, low=11.0, close=12.0)
        self.assertEqual(indicator.value, 9.5)
        self.assertTrue(indicator.is_uptrend)
        indicator.update(high=15.0, low=13.0, close=14.0)
        self.assertEqual(indicator.value, 11.25)
        indicator.update(high=12.0, low=10.0, close=11.0)
        self.assertEqual(indicator.value, 14.375)
        self.assertFalse(indicator.is_uptrend)
        indicator.update(high=10.0, low=8.0, close=9.0)
        self.assertEqual(indicator.value, 12.1875)


class SourceLifecycleTest(unittest.TestCase):
    def test_signal_direction_is_strict_around_stop(self) -> None:
        self.assertEqual(target_side(101.0, 100.0), 1)
        self.assertEqual(target_side(99.0, 100.0), -1)
        self.assertEqual(target_side(100.0, 100.0), 0)
        self.assertEqual(target_side(100.0, None), 0)

    def test_reversal_quantity_closes_then_opens_source_size(self) -> None:
        self.assertEqual(
            target_order_quantity(
                current_side=-1,
                target=1,
                configured_quantity=1.0,
                open_quantity=1.0,
            ),
            2.0,
        )
        self.assertEqual(
            target_order_quantity(
                current_side=1,
                target=1,
                configured_quantity=1.0,
                open_quantity=1.0,
            ),
            0.0,
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["AtrDynamicProfitTargetStopLossConfig", "AtrDynamicProfitTargetStopLossStrategy"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("atr_dynamic_profit_target_stop_loss", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "AtrDynamicProfitTargetStopLossStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AtrDynamicProfitTargetStopLossConfig")



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=10.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=10.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=900001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=10.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=10.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=900001.0,
            )

if __name__ == "__main__":
    unittest.main()
