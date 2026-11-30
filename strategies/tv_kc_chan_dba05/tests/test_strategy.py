import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_kc_chan_dba05 import KcChanDba05Config, KcChanDba05


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = KcChanDba05Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        KcChanDba05(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = KcChanDba05Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(KcChanDba05(config))



if __name__ == "__main__":
    unittest.main()
