from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_trend_ema_rsi_macd import __all__
from strategies.dual_trend_ema_rsi_macd.strategy import DualTrendEmaRsiMacd
from strategies.dual_trend_ema_rsi_macd.strategy import DualTrendEmaRsiMacdConfig
from strategies.dual_trend_ema_rsi_macd.strategy import _PineRsi
from strategies.dual_trend_ema_rsi_macd.strategy import dual_trend_signal


class SignalTest(unittest.TestCase):
    def test_long_requires_ema_cross_rsi_filter_and_positive_macd(self) -> None:
        self.assertEqual(dual_trend_signal(-1.0, 1.0, 69.0, 70.0, 30.0, 2.0, 1.0), "LONG")
        self.assertIsNone(dual_trend_signal(-1.0, 1.0, 70.0, 70.0, 30.0, 2.0, 1.0))
        self.assertIsNone(dual_trend_signal(-1.0, 1.0, 69.0, 70.0, 30.0, 1.0, 1.0))

    def test_short_requires_ema_cross_rsi_filter_and_negative_macd(self) -> None:
        self.assertEqual(dual_trend_signal(1.0, -1.0, 31.0, 70.0, 30.0, -2.0, -1.0), "SHORT")
        self.assertIsNone(dual_trend_signal(1.0, -1.0, 30.0, 70.0, 30.0, -2.0, -1.0))
        self.assertIsNone(dual_trend_signal(1.0, -1.0, 31.0, 70.0, 30.0, -1.0, -1.0))

    def test_macd_confirmation_is_not_a_macd_crossover_requirement(self) -> None:
        self.assertEqual(dual_trend_signal(-0.1, 0.1, 50.0, 70.0, 30.0, 5.0, 4.0), "LONG")


class PineRsiTest(unittest.TestCase):
    def test_constant_prices_initialize_to_neutral_rsi(self) -> None:
        indicator = _PineRsi(3)
        for close in (10.0, 10.0, 10.0, 10.0):
            indicator.update_raw(close)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 50.0)

    def test_rising_prices_initialize_to_one_hundred(self) -> None:
        indicator = _PineRsi(3)
        for close in (1.0, 2.0, 3.0, 4.0):
            indicator.update_raw(close)
        self.assertEqual(indicator.value, 100.0)
        indicator.reset()
        self.assertFalse(indicator.initialized)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["DualTrendEmaRsiMacd", "DualTrendEmaRsiMacdConfig"])
        self.assertTrue(issubclass(DualTrendEmaRsiMacdConfig, StrategyConfig))
        self.assertTrue(issubclass(DualTrendEmaRsiMacd, Strategy))


if __name__ == "__main__":
    unittest.main()
