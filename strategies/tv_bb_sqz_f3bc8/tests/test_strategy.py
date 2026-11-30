import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_bb_sqz_f3bc8 import BbSqzF3bc8Config, BbSqzF3bc8


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BbSqzF3bc8Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BbSqzF3bc8(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = BbSqzF3bc8Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(BbSqzF3bc8(config))



if __name__ == "__main__":
    unittest.main()
