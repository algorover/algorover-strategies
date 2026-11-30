from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from strategies.buy_sell_strat import BuySellStratConfig
from strategies.buy_sell_strat import BuySellStratStrategy
from strategies.buy_sell_strat.strategy import signal_direction


class SignalDirectionTest(unittest.TestCase):
    def test_returns_buy_for_the_original_upward_conditions(self) -> None:
        result = signal_direction(
            99.0,
            100.0,
            101.0,
            100.0,
            (103.0, 99.0, 101.0, 105.0),
            120.0,
            (100.0, 100.0, 100.0, 100.0, 100.0),
            0.85,
        )
        self.assertEqual(result, OrderSide.BUY)

    def test_returns_sell_for_the_original_downward_conditions(self) -> None:
        result = signal_direction(
            101.0,
            100.0,
            99.0,
            100.0,
            (101.0, 105.0, 103.0, 98.0),
            120.0,
            (100.0, 100.0, 100.0, 100.0, 100.0),
            0.85,
        )
        self.assertEqual(result, OrderSide.SELL)

    def test_uses_previous_five_bars_for_the_volume_average(self) -> None:
        result = signal_direction(
            99.0,
            100.0,
            101.0,
            100.0,
            (103.0, 99.0, 101.0, 105.0),
            117.0,
            (100.0, 100.0, 100.0, 100.0, 100.0),
            0.85,
        )
        self.assertIsNone(result)

    def test_requires_the_price_to_cross_on_the_same_bar(self) -> None:
        result = signal_direction(
            100.0,
            99.0,
            101.0,
            100.0,
            (103.0, 99.0, 101.0, 105.0),
            120.0,
            (100.0, 100.0, 100.0, 100.0, 100.0),
            0.85,
        )
        self.assertIsNone(result)


class PackageExportsTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(BuySellStratConfig, StrategyConfig))
        self.assertTrue(issubclass(BuySellStratStrategy, Strategy))


if __name__ == "__main__":
    unittest.main()
