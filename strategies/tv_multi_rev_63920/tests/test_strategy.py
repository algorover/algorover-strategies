import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_multi_rev_63920 import MultiRev63920Config, MultiRev63920


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MultiRev63920Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MultiRev63920(config)



if __name__ == "__main__":
    unittest.main()
