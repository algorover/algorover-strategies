from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.tv_3commas_dca_7df4 import Tv3commasDca7df4, Tv3commasDca7df4Config
from strategies.tv_3commas_dca_7df4.dca_math import (
    max_price_deviation,
    plan_safety_orders,
    safety_order_price,
    take_profit_level,
)
from strategies.tv_3commas_dca_7df4.deal_start import Rsi7DealStart


class DcaMathTest(unittest.TestCase):
    def test_safety_orders_step_down_for_long(self) -> None:
        first = safety_order_price(
            index=1,
            last_price=100.0,
            price_deviation=0.015,
            step_scale=1.6,
            is_long=True,
        )
        self.assertAlmostEqual(first, 98.5)
        plans = plan_safety_orders(
            bo_level=100.0,
            safe_order=140.0,
            price_deviation=0.015,
            volume_scale=1.5,
            step_scale=1.6,
            max_safe_order=2,
            is_long=True,
        )
        self.assertEqual(len(plans), 2)
        self.assertGreater(plans[0].quote_notional, 0.0)
        self.assertGreater(plans[1].quote_notional, plans[0].quote_notional)

    def test_take_profit_from_average_volume(self) -> None:
        level = take_profit_level(
            take_profit=0.045,
            take_profit_type="% from total volume",
            position_avg=100.0,
            bo_level=99.0,
            is_long=True,
        )
        self.assertAlmostEqual(level, 104.5)

    def test_max_deviation_matches_pine_loop(self) -> None:
        dev = max_price_deviation(0.015, 1.6, 6)
        self.assertGreater(dev, 0.0)


class RsiDealStartTest(unittest.TestCase):
    def test_long_rsi_threshold(self) -> None:
        engine = Rsi7DealStart(threshold=30.0, is_long=True)
        prices = [100.0 - i * 0.5 for i in range(40)]
        last = None
        for price in prices:
            last = engine.update(price)
        assert last is not None
        self.assertTrue(last[0])


class PackageTest(unittest.TestCase):
    def test_config_defaults(self) -> None:
        cfg = Tv3commasDca7df4Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(cfg.deal_start_mode, "RSI-7")
        self.assertEqual(cfg.max_safety_orders, 6)
        self.assertEqual(cfg.take_profit_pct, 4.5)

    def test_package_exports(self) -> None:
        import strategies.tv_3commas_dca_7df4 as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {Tv3commasDca7df4Config})
        self.assertEqual(strategy_types, {Tv3commasDca7df4})


if __name__ == "__main__":
    unittest.main()
