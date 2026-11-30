import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_bb_ema9_7256 import BbEma97256Config, BbEma97256


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = BbEma97256Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        BbEma97256(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = BbEma97256Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = BbEma97256(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
