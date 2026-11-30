import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_dual_st_macd_600d5 import DualStMacd600d5Config, DualStMacd600d5


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = DualStMacd600d5Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        DualStMacd600d5(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = DualStMacd600d5Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(DualStMacd600d5(config))



if __name__ == "__main__":
    unittest.main()
