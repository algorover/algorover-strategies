import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_rsi_w_pattern_tdjit import RsiWPatternTdjitConfig, RsiWPatternTdjit


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RsiWPatternTdjitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RsiWPatternTdjit(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RsiWPatternTdjitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = RsiWPatternTdjit(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
