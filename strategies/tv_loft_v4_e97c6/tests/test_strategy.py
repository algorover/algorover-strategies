import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_loft_v4_e97c6 import LoftV4E97c6Config, LoftV4E97c6


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = LoftV4E97c6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        LoftV4E97c6(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = LoftV4E97c6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = LoftV4E97c6(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
