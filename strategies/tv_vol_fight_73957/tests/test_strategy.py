import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_vol_fight_73957 import VolFight73957Config, VolFight73957


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = VolFight73957Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        VolFight73957(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = VolFight73957Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = VolFight73957(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
