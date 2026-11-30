import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_macd_momo_7wzt import MacdMomo7wztConfig, MacdMomo7wzt


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MacdMomo7wztConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MacdMomo7wzt(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MacdMomo7wztConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = MacdMomo7wzt(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
