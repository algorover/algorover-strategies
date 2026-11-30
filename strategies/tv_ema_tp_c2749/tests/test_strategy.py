import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ema_tp_c2749 import EmaTpC2749Config, EmaTpC2749


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        c = EmaTpC2749Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(c.ema_fast, 20)
        EmaTpC2749(c)



if __name__ == "__main__":
    unittest.main()
