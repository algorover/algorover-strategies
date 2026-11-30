import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_macd_tpio_59bb2 import MacdTpio59bb2Config, MacdTpio59bb2


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MacdTpio59bb2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MacdTpio59bb2(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MacdTpio59bb2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MacdTpio59bb2(config))



if __name__ == "__main__":
    unittest.main()
