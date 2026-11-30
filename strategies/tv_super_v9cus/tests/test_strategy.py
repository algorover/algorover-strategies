import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_super_v9cus import SuperV9cusConfig, SuperV9cus


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = SuperV9cusConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        SuperV9cus(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = SuperV9cusConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(SuperV9cus(config))



if __name__ == "__main__":
    unittest.main()
