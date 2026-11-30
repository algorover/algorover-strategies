import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_mkt_trend_lv_460c6 import MktTrendLv460c6Config, MktTrendLv460c6


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MktTrendLv460c6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MktTrendLv460c6(config)



if __name__ == "__main__":
    unittest.main()
