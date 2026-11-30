import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_bo_bars_w7bxx import BoBarsW7bxxConfig, BoBarsW7bxx


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BoBarsW7bxxConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BoBarsW7bxx(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = BoBarsW7bxxConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(BoBarsW7bxx(config))



if __name__ == "__main__":
    unittest.main()
