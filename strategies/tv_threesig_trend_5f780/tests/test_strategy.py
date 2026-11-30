import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_threesig_trend_5f780 import ThreesigTrend5f780Config, ThreesigTrend5f780


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = ThreesigTrend5f780Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.avg_len, 50)
        ThreesigTrend5f780(c)



if __name__ == "__main__":
    unittest.main()
