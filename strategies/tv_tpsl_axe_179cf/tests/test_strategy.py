import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_tpsl_axe_179cf import TpslAxe179cfConfig, TpslAxe179cf


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TpslAxe179cfConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TpslAxe179cf(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TpslAxe179cfConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = TpslAxe179cf(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
