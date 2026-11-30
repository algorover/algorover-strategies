import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_liq_zone_4863e import LiqZone4863eConfig, LiqZone4863e


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = LiqZone4863eConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.confirm_window, 2)
        LiqZone4863e(c)



if __name__ == "__main__":
    unittest.main()
