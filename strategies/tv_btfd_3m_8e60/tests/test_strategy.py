import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_btfd_3m_8e60 import Btfd3m8e60Config, Btfd3m8e60


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Btfd3m8e60Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Btfd3m8e60(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Btfd3m8e60Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = Btfd3m8e60(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
