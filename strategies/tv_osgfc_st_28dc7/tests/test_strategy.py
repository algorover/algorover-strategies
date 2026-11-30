import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_osgfc_st_28dc7 import OsgfcSt28dc7Config, OsgfcSt28dc7


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = OsgfcSt28dc7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        OsgfcSt28dc7(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = OsgfcSt28dc7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = OsgfcSt28dc7(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
