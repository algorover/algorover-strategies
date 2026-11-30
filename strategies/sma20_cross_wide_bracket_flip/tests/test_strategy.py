import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma20_cross_wide_bracket_flip import (
    Sma20CrossWideBracketFlip,
    Sma20CrossWideBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = Sma20CrossWideBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            breakout_period=5,
        )
        self.strategy = Sma20CrossWideBracketFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.take_profit_pct, 3.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(20):
            close += 30.0 if index % 2 == 0 else -15.0
            long_sig, short_sig = self.strategy._advance(close, trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(short_sig)
        long_sig, short_sig = self.strategy._advance(close + 50.0, trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
