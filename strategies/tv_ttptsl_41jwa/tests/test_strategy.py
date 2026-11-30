import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_ttptsl_41jwa import TvTtptsl41jwa, TvTtptsl41jwaConfig


class PackageTests(unittest.TestCase):
    def test_config(self):
        c = TvTtptsl41jwaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        TvTtptsl41jwa(c)


if __name__ == "__main__":
    unittest.main()
