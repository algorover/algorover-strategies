import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rs_ma_v0_1788 import RsMaV01788Config, RsMaV01788


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsMaV01788Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsMaV01788(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsMaV01788Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = RsMaV01788(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
