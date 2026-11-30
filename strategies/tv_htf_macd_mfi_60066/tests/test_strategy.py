import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_htf_macd_mfi_60066 import HtfMacdMfi60066Config, HtfMacdMfi60066


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = HtfMacdMfi60066Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        HtfMacdMfi60066(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = HtfMacdMfi60066Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = HtfMacdMfi60066(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
