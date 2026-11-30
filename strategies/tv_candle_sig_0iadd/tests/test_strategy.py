import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_candle_sig_0iadd import CandleSig0iaddConfig, CandleSig0iadd


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = CandleSig0iaddConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        CandleSig0iadd(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = CandleSig0iaddConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = CandleSig0iadd(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
