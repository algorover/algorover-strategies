from __future__ import annotations

import unittest

from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision

from strategies.advanced_macd_limited_martingale import __all__
from strategies.advanced_macd_limited_martingale.strategy import AdvancedMacdLimitedMartingale
from strategies.advanced_macd_limited_martingale.strategy import AdvancedMacdLimitedMartingaleConfig
from strategies.advanced_macd_limited_martingale.strategy import _Macd
from strategies.advanced_macd_limited_martingale.strategy import exit_triggered
from strategies.advanced_macd_limited_martingale.strategy import macd_cross_signal
from strategies.advanced_macd_limited_martingale.strategy import next_martingale_state


class SignalTest(unittest.TestCase):
    def test_bullish_and_bearish_crosses_preserve_direction(self) -> None:
        self.assertEqual(macd_cross_signal(-0.1, 0.2), "LONG")
        self.assertEqual(macd_cross_signal(0.1, -0.2), "SHORT")

    def test_zero_touch_requires_crossing_away_from_zero(self) -> None:
        self.assertIsNone(macd_cross_signal(0.2, 0.0))
        self.assertEqual(macd_cross_signal(0.0, 0.2), "LONG")


class ExitTest(unittest.TestCase):
    def test_long_take_profit_and_stop_loss(self) -> None:
        self.assertTrue(exit_triggered(1, 101.0, 100.0, 0.01, 0.01))
        self.assertTrue(exit_triggered(1, 99.0, 100.0, 0.01, 0.01))
        self.assertFalse(exit_triggered(1, 100.5, 100.0, 0.01, 0.01))

    def test_short_take_profit_and_stop_loss(self) -> None:
        self.assertTrue(exit_triggered(-1, 100.0 / 1.01, 100.0, 0.01, 0.01))
        self.assertTrue(exit_triggered(-1, 100.0 / 0.99, 100.0, 0.01, 0.01))


class MartingaleTest(unittest.TestCase):
    def test_loss_doubles_each_bar_until_source_limit_then_resets(self) -> None:
        size_multiplier = 1.0
        count = 0
        expected = [(2.0, 1), (4.0, 2), (8.0, 3), (1.0, 0)]
        for state in expected:
            size_multiplier, count = next_martingale_state(
                -1.0,
                0.0,
                size_multiplier,
                count,
                2.0,
                3,
            )
            self.assertEqual((size_multiplier, count), state)

    def test_non_loss_resets_quantity_and_count(self) -> None:
        self.assertEqual(
            next_martingale_state(1.0, 0.0, 8.0, 3, 2.0, 3),
            (1.0, 0),
        )


class IndicatorTest(unittest.TestCase):
    def test_default_indicator_warms_after_slow_and_signal_periods(self) -> None:
        indicator = _Macd(15, 30, 9)
        for close in range(38):
            indicator.update_raw(float(close))
        self.assertTrue(indicator.initialized)
        self.assertIsNotNone(indicator.previous_histogram)

    def test_reset_clears_indicator_state(self) -> None:
        indicator = _Macd(2, 3, 2)
        for close in (1.0, 2.0, 3.0, 4.0):
            indicator.update_raw(close)
        indicator.reset()
        self.assertFalse(indicator.initialized)
        self.assertIsNone(indicator.previous_histogram)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["AdvancedMacdLimitedMartingale", "AdvancedMacdLimitedMartingaleConfig"],
        )
        self.assertTrue(issubclass(AdvancedMacdLimitedMartingaleConfig, ManagedStrategyConfig))
        self.assertTrue(issubclass(AdvancedMacdLimitedMartingale, Strategy))

    def test_martingale_exposure_cap_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "maximum Martingale order fraction"):
            AdvancedMacdLimitedMartingale(
                AdvancedMacdLimitedMartingaleConfig(
                    instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                    ),
                    initial_capital=100_000,
                    order_fraction=0.2,
                    martingale_multiplier=2.0,
                    max_martingale_count=3,
                ),
            )

    def test_config_exposes_v3_equivalent_leverage(self) -> None:
        config = AdvancedMacdLimitedMartingaleConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.5,
        )
        self.assertEqual(config.max_equivalent_leverage, 1.5)

    def test_v3_exposure_snapshot_is_counted_before_next_martingale_entry(self) -> None:
        kwargs = dict(
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100_000.0,
            current_gross_exposure=90_000.0,
            reserved_open_order_exposure=0.0,
            strategy_size_multiplier=2.0,
        )
        with self.assertRaises(OrderSizingError) as caught:
            capital_fraction_decision(**kwargs)
        self.assertEqual(caught.exception.code.name.lower(), "exposure_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
