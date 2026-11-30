import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_trend_rev_yyoxi import TrendRevYyoxiConfig, TrendRevYyoxi


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = TrendRevYyoxiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.delta, 1.0)
        TrendRevYyoxi(c)



if __name__ == "__main__":
    unittest.main()
