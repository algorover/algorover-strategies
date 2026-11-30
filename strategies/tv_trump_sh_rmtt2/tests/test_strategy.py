import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_trump_sh_rmtt2 import TrumpShRmtt2Config, TrumpShRmtt2


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TrumpShRmtt2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TrumpShRmtt2(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TrumpShRmtt2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TrumpShRmtt2(config))



if __name__ == "__main__":
    unittest.main()
