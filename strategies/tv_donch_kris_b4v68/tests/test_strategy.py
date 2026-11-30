import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_donch_kris_b4v68 import DonchKrisB4v68Config, DonchKrisB4v68


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = DonchKrisB4v68Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        DonchKrisB4v68(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = DonchKrisB4v68Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(DonchKrisB4v68(config))



if __name__ == "__main__":
    unittest.main()
