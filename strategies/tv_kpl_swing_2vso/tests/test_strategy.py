import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_kpl_swing_2vso import KplSwing2vsoConfig, KplSwing2vso


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = KplSwing2vsoConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.length, 20)
        KplSwing2vso(c)



if __name__ == "__main__":
    unittest.main()
