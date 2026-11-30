import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.inside_bar_breakout import InsideBarBreakout, InsideBarBreakoutConfig
from strategies.inside_bar_breakout.strategy import Candle, breakout_side


class SignalTests(unittest.TestCase):
    def test_inside_bar_bullish_breakout(self):
        side = breakout_side(
            Candle(100.0, 110.0, 90.0, 105.0),
            Candle(104.0, 108.0, 92.0, 103.0),
            Candle(103.0, 112.0, 101.0, 111.0),
        )
        self.assertEqual(side, OrderSide.BUY)

    def test_outside_bar_bearish_breakout(self):
        side = breakout_side(
            Candle(100.0, 110.0, 90.0, 105.0),
            Candle(105.0, 112.0, 88.0, 101.0),
            Candle(101.0, 103.0, 86.0, 87.0),
        )
        self.assertEqual(side, OrderSide.SELL)

    def test_breakout_requires_previous_pattern(self):
        side = breakout_side(
            Candle(100.0, 110.0, 90.0, 105.0),
            Candle(101.0, 111.0, 91.0, 104.0),
            Candle(104.0, 114.0, 103.0, 113.0),
        )
        self.assertIsNone(side)


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = InsideBarBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            target_profit_percent=3.0,
            stop_loss_percent=1.0,
        )
        strategy = InsideBarBreakout(config)
        self.assertEqual(float(strategy.config.target_profit_percent), 3.0)
        self.assertEqual(float(strategy.config.stop_loss_percent), 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = document["strategy"]
        config = InsideBarBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            target_profit_percent=strategy_values["target_profit_percent"],
            stop_loss_percent=strategy_values["stop_loss_percent"],
            warmup_days=strategy_values["warmup_days"],
            initial_capital=strategy_values["initial_capital"],
            order_fraction=strategy_values["order_fraction"],
        )
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(float(config.target_profit_percent), 0.0)
        self.assertGreater(float(config.stop_loss_percent), 0.0)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "inside_bar_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, InsideBarBreakout)
        self.assertIs(descriptor.config_cls, InsideBarBreakoutConfig)


if __name__ == "__main__":
    unittest.main()
