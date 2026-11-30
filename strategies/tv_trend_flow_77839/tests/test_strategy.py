import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_trend_flow_77839 import TrendFlow77839Config, TrendFlow77839


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TrendFlow77839Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TrendFlow77839(config)



if __name__ == "__main__":
    unittest.main()
