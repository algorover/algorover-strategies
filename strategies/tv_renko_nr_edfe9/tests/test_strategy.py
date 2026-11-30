import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_renko_nr_edfe9 import RenkoNrEdfe9Config, RenkoNrEdfe9


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = RenkoNrEdfe9Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.brick_size, 3.0)
        RenkoNrEdfe9(c)



if __name__ == "__main__":
    unittest.main()
