from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.common.component import TestClock
from nautilus_trader.common.factories import OrderFactory
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import StrategyId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.inside_bar_momentum.strategy import InsideBarMomentum
from strategies.inside_bar_momentum.strategy import InsideBarMomentumConfig
from strategies.inside_bar_momentum.strategy import calculate_inside_bar_setup


class InsideBarMomentumTests(unittest.TestCase):
    def test_fmz_defaults_construct_config(self) -> None:
        config = InsideBarMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            stop_entry_fraction=0.10,
            stop_loss_fraction=0.20,
            take_profit_fraction=0.80,
            risk_fraction=0.02,
            warmup_days=2,
        )
        self.assertEqual(float(config.stop_entry_fraction), 0.10)
        self.assertEqual(float(config.stop_loss_fraction), 0.20)
        self.assertEqual(float(config.take_profit_fraction), 0.80)
        self.assertEqual(float(config.risk_fraction), 0.02)

    def test_bullish_inside_bar_levels(self) -> None:
        setup = calculate_inside_bar_setup(100, 112, 92, 108, 110, 94, 0.1, 0.2, 0.8)
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup.side, OrderSide.BUY)
        self.assertAlmostEqual(setup.entry, 114)
        self.assertAlmostEqual(setup.stop_loss, 108)
        self.assertAlmostEqual(setup.take_profit, 128)

    def test_bearish_inside_bar_levels(self) -> None:
        setup = calculate_inside_bar_setup(108, 112, 92, 100, 110, 94, 0.1, 0.2, 0.8)
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup.side, OrderSide.SELL)
        self.assertAlmostEqual(setup.entry, 90)
        self.assertAlmostEqual(setup.stop_loss, 96)
        self.assertAlmostEqual(setup.take_profit, 76)

    def test_non_inside_and_doji_produce_no_setup(self) -> None:
        self.assertIsNone(calculate_inside_bar_setup(100, 112, 92, 108, 113, 94, 0.1, 0.2, 0.8))
        self.assertIsNone(calculate_inside_bar_setup(100, 112, 92, 100, 110, 94, 0.1, 0.2, 0.8))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = InsideBarMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            stop_entry_fraction=strategy["stop_entry_fraction"],
            stop_loss_fraction=strategy["stop_loss_fraction"],
            take_profit_fraction=strategy["take_profit_fraction"],
            risk_fraction=strategy["risk_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("inside_bar_momentum", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, InsideBarMomentum)
        self.assertIs(descriptor.config_cls, InsideBarMomentumConfig)

    def test_nautilus_stop_market_factory_call(self) -> None:
        factory = OrderFactory(TraderId("TRADER-001"), StrategyId("S-001"), TestClock())
        order = factory.stop_market(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            order_side=OrderSide.BUY,
            quantity=Quantity.from_int(1),
            trigger_price=Price.from_str("101"),
        )
        self.assertEqual(order.order_type, OrderType.STOP_MARKET)


if __name__ == "__main__":
    unittest.main()
