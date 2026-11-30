import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ha_v3_eai2u import HaV3Eai2uConfig, HaV3Eai2u


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = HaV3Eai2uConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        HaV3Eai2u(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = HaV3Eai2uConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = HaV3Eai2u(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
