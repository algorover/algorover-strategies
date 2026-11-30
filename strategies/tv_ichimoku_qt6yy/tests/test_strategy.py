import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ichimoku_qt6yy import IchimokuQt6yyConfig, IchimokuQt6yy


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = IchimokuQt6yyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.displacement, 26)
        IchimokuQt6yy(c)



if __name__ == "__main__":
    unittest.main()
