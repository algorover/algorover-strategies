import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.relative_return_ma_long import RelativeReturnMaLong, RelativeReturnMaLongConfig


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RelativeReturnMaLongConfig(
            trade_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            index_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            index_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            loopback=5,
            ma_length=3,
        )
        self.strategy = RelativeReturnMaLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.loopback, 5)

    def test_advance_numeric_path(self) -> None:
        for close in range(100, 120):
            self.strategy._update_index(float(close))
        for close in range(100, 120):
            self.strategy._update_trade(float(close), trade=False)
        result = self.strategy._update_trade(125.0, trade=True)
        self.assertIsInstance(result, bool)


if __name__ == "__main__":
    unittest.main()
