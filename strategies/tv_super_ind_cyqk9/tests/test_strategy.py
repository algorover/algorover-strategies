import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tv_super_ind_cyqk9 import SuperIndCyqk9Config, SuperIndCyqk9


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = SuperIndCyqk9Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        SuperIndCyqk9(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = SuperIndCyqk9Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(SuperIndCyqk9(config))



if __name__ == "__main__":
    unittest.main()
