from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from strategies.ema_rsi_macd_dynamic_tp_sl import EmaRsiMacdDynamicTpSlStrategy
from strategies.ema_rsi_macd_dynamic_tp_sl import EmaRsiMacdDynamicTpSlStrategyConfig
from strategies.ema_rsi_macd_dynamic_tp_sl.strategy import _WilderRsi
from strategies.ema_rsi_macd_dynamic_tp_sl.strategy import protective_prices
from strategies.ema_rsi_macd_dynamic_tp_sl.strategy import signal_direction


class SignalDirectionTest(unittest.TestCase):
    def test_returns_buy_for_every_confirmed_upward_condition(self) -> None:
        result = signal_direction(
            99.0,
            100.0,
            101.0,
            100.0,
            98.0,
            55.0,
            50.0,
            1.0,
            102.0,
            101.0,
            103.0,
        )
        self.assertEqual(result, OrderSide.BUY)

    def test_returns_sell_for_every_confirmed_downward_condition(self) -> None:
        result = signal_direction(
            101.0,
            100.0,
            99.0,
            100.0,
            102.0,
            45.0,
            50.0,
            -1.0,
            98.0,
            99.0,
            97.0,
        )
        self.assertEqual(result, OrderSide.SELL)

    def test_rejects_signal_when_macd_histogram_is_zero(self) -> None:
        result = signal_direction(
            99.0,
            100.0,
            101.0,
            100.0,
            98.0,
            55.0,
            50.0,
            0.0,
            102.0,
            101.0,
            103.0,
        )
        self.assertIsNone(result)


class ProtectivePricesTest(unittest.TestCase):
    def test_uses_instrument_ticks_for_long_levels(self) -> None:
        self.assertEqual(
            protective_prices(100.0, OrderSide.BUY, 10, 10, 0.1),
            (101.0, 99.0),
        )

    def test_uses_instrument_ticks_for_short_levels(self) -> None:
        self.assertEqual(
            protective_prices(100.0, OrderSide.SELL, 10, 10, 0.1),
            (99.0, 101.0),
        )

class WilderRsiTest(unittest.TestCase):
    def test_initializes_after_the_configured_number_of_changes(self) -> None:
        indicator = _WilderRsi(3)
        for value in (10.0, 11.0, 10.0):
            indicator.update_raw(value)
        self.assertFalse(indicator.initialized)
        indicator.update_raw(12.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value, 75.0)


class PackageExportsTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(EmaRsiMacdDynamicTpSlStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(EmaRsiMacdDynamicTpSlStrategy, Strategy))


if __name__ == "__main__":
    unittest.main()
