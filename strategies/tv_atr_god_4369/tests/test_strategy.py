import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_atr_god_4369 import TvAtrGod4369, TvAtrGod4369Config


class PackageTests(unittest.TestCase):
    def test_config(self):
        c = TvAtrGod4369Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        TvAtrGod4369(c)


if __name__ == "__main__":
    unittest.main()
