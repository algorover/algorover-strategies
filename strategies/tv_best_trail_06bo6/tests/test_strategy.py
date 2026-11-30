import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_best_trail_06bo6 import BestTrail06bo6Config, BestTrail06bo6


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = BestTrail06bo6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.trail_pct, 0.03)
        BestTrail06bo6(c)



if __name__ == "__main__":
    unittest.main()
