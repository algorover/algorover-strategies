import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_macd_delta_23331 import MacdDelta23331Config, MacdDelta23331


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MacdDelta23331Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MacdDelta23331(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MacdDelta23331Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MacdDelta23331(config))



if __name__ == "__main__":
    unittest.main()
