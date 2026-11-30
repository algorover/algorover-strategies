import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_template_9332b import RsiTemplate9332bConfig, RsiTemplate9332b


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = RsiTemplate9332bConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.rsi_length, 14)
        RsiTemplate9332b(c)



if __name__ == "__main__":
    unittest.main()
