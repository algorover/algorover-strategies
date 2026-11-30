import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_flexi_st_db4b7 import FlexiStDb4b7Config, FlexiStDb4b7


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = FlexiStDb4b7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.st_len, 10)
        FlexiStDb4b7(c)



if __name__ == "__main__":
    unittest.main()
