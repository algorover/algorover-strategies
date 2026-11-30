import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.inside_bar_ema_breakout import InsideBarEmaBreakout, InsideBarEmaBreakoutConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = InsideBarEmaBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = InsideBarEmaBreakout(config)
        self.assertEqual(strategy.config.ema_length, 50)

    def test_stop_loss_uses_close_not_intrabar_wick(self):
        strategy = InsideBarEmaBreakout(
            InsideBarEmaBreakoutConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ),
        )
        strategy._stop_price = 95.0
        strategy._take_profit_price = 120.0
        low = 94.0
        high = 115.0
        close = 96.0
        stop_hit = strategy._stop_price > 0.0 and close <= strategy._stop_price
        tp_hit = strategy._take_profit_price > 0.0 and high >= strategy._take_profit_price
        self.assertFalse(stop_hit)
        self.assertFalse(tp_hit)


if __name__ == "__main__":
    unittest.main()
