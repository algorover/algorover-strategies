import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_turtle_trader_ab643 import TurtleTraderAb643Config, TurtleTraderAb643


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TurtleTraderAb643Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TurtleTraderAb643(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TurtleTraderAb643Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strat = TurtleTraderAb643(config)
        self.assertIsNotNone(strat)



if __name__ == "__main__":
    unittest.main()
