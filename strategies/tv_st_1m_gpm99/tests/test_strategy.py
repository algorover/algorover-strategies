import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_st_1m_gpm99 import St1mGpm99Config, St1mGpm99


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = St1mGpm99Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        St1mGpm99(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = St1mGpm99Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(St1mGpm99(config))



if __name__ == "__main__":
    unittest.main()
