import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_y_pmax_mqofi import TvYPmaxMqofi, TvYPmaxMqofiConfig


class PackageTests(unittest.TestCase):
    def test_config(self):
        c = TvYPmaxMqofiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        TvYPmaxMqofi(c)


if __name__ == "__main__":
    unittest.main()
