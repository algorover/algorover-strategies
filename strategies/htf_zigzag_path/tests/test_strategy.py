import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.htf_zigzag_path import HtfZigzagPath
from strategies.htf_zigzag_path import HtfZigzagPathConfig
from strategies.htf_zigzag_path.strategy import _position_transition
from strategies.htf_zigzag_path.strategy import _signal_side


class HtfZigzagPathTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self):
        config = HtfZigzagPathConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        strategy = HtfZigzagPath(config)

        self.assertEqual(float(strategy.config.order_fraction), 0.00061146)
        self.assertEqual(
            str(strategy.config.bar_type),
            "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
        )

    def test_bearish_candle_selects_long(self):
        self.assertEqual(_signal_side(101.0, 100.0), OrderSide.BUY)

    def test_bullish_candle_selects_short(self):
        self.assertEqual(_signal_side(100.0, 101.0), OrderSide.SELL)

    def test_doji_does_not_change_position(self):
        self.assertIsNone(_signal_side(100.0, 100.0))

    def test_same_direction_signal_does_not_pyramid(self):
        self.assertEqual(_position_transition(OrderSide.BUY, True, False), (False, False))

    def test_opposite_signal_reverses_position(self):
        self.assertEqual(_position_transition(OrderSide.SELL, True, False), (True, True))


if __name__ == "__main__":
    unittest.main()
