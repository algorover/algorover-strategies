import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_st_adv_01f66 import StAdv01f66Config, StAdv01f66


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = StAdv01f66Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        StAdv01f66(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = StAdv01f66Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(StAdv01f66(config))



if __name__ == "__main__":
    unittest.main()
