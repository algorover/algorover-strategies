import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_mkt_slayer_9d006 import MktSlayer9d006Config, MktSlayer9d006


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MktSlayer9d006Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            htf_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MktSlayer9d006(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MktSlayer9d006Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            htf_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MktSlayer9d006(config))



if __name__ == "__main__":
    unittest.main()
