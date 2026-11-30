from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.candle_strength.strategy import CandleStrength
from strategies.candle_strength.strategy import CandleStrengthConfig
from strategies.candle_strength.strategy import _candle_side


class CandleStrengthTests(unittest.TestCase):
    def test_config_constructs_with_source_bar_type(self) -> None:
        config = CandleStrengthConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
        )

        strategy = CandleStrength(config)

        self.assertEqual(strategy.config.order_fraction, 0.30)
        self.assertEqual(strategy.config.leverage, 1.0)

    def test_bullish_candle_selects_long(self) -> None:
        self.assertEqual(_candle_side(100.0, 101.0), OrderSide.BUY)

    def test_bearish_candle_selects_short(self) -> None:
        self.assertEqual(_candle_side(101.0, 100.0), OrderSide.SELL)

    def test_doji_preserves_position(self) -> None:
        self.assertIsNone(_candle_side(100.0, 100.0))

    def test_rejects_fraction_above_full_balance(self) -> None:
        config = CandleStrengthConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=1.01,
        )

        with self.assertRaisesRegex(ValueError, "order_fraction must be <= 1"):
            CandleStrength(config)


if __name__ == "__main__":
    unittest.main()
