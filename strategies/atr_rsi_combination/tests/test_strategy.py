from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.atr_rsi_combination import AtrRsiCombinationStrategy
from strategies.atr_rsi_combination import AtrRsiCombinationStrategyConfig
from strategies.atr_rsi_combination.strategy import RSI_BUY
from strategies.atr_rsi_combination.strategy import RSI_NONE
from strategies.atr_rsi_combination.strategy import RSI_SELL
from strategies.atr_rsi_combination.strategy import SourceAtrFilter
from strategies.atr_rsi_combination.strategy import source_action
from strategies.atr_rsi_combination.strategy import source_rsi_status


class SourceSignalTest(unittest.TestCase):
    def test_rsi_thresholds_are_strict_and_keep_source_direction(self) -> None:
        self.assertEqual(source_rsi_status(29.99), RSI_BUY)
        self.assertEqual(source_rsi_status(30.0), RSI_NONE)
        self.assertEqual(source_rsi_status(70.0), RSI_NONE)
        self.assertEqual(source_rsi_status(70.01), RSI_SELL)

    def test_inactive_atr_does_not_change_latch(self) -> None:
        self.assertEqual(
            source_action(atr_active=False, rsi=10.0, last_status=RSI_SELL),
            (RSI_NONE, RSI_SELL),
        )

    def test_neutral_rsi_does_not_clear_latch(self) -> None:
        self.assertEqual(
            source_action(atr_active=True, rsi=50.0, last_status=RSI_BUY),
            (RSI_NONE, RSI_BUY),
        )
        self.assertEqual(
            source_action(atr_active=True, rsi=20.0, last_status=RSI_BUY),
            (RSI_NONE, RSI_BUY),
        )

    def test_opposite_signal_updates_latch(self) -> None:
        self.assertEqual(
            source_action(atr_active=True, rsi=80.0, last_status=RSI_BUY),
            (RSI_SELL, RSI_SELL),
        )


class SourceAtrFilterTest(unittest.TestCase):
    def test_filter_divides_recent_atr_sum_by_atr_period(self) -> None:
        indicator = SourceAtrFilter(atr_period=2, atrma_period=3)
        for close in (10.0, 11.0, 12.0, 13.0):
            indicator.update(close + 1.0, close - 1.0, close)
        self.assertTrue(indicator.initialized)
        self.assertFalse(indicator.active)

        indicator.update(20.0, 10.0, 20.0)
        self.assertTrue(indicator.active)

    def test_reset_clears_warmup_state(self) -> None:
        indicator = SourceAtrFilter(atr_period=2, atrma_period=2)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(12.0, 10.0, 11.0)
        indicator.update(13.0, 11.0, 12.0)
        self.assertTrue(indicator.initialized)
        indicator.reset()
        self.assertFalse(indicator.initialized)
        self.assertIsNone(indicator.value)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.atr_rsi_combination as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AtrRsiCombinationStrategyConfig])
        self.assertEqual(strategies, [AtrRsiCombinationStrategy])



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
