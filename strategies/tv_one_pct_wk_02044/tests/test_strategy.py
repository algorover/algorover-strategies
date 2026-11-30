import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_one_pct_wk_02044 import OnePctWk02044Config, OnePctWk02044


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = OnePctWk02044Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.dip_pct, 0.01)
        OnePctWk02044(c)



if __name__ == "__main__":
    unittest.main()
