import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_forex_win_b37764 import ForexWinB37764Config, ForexWinB37764


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ForexWinB37764Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ForexWinB37764(config)



if __name__ == "__main__":
    unittest.main()
