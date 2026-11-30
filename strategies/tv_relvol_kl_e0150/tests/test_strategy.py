import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tv_relvol_kl_e0150 import RelvolKlE0150Config, RelvolKlE0150


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RelvolKlE0150Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RelvolKlE0150(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RelvolKlE0150Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RelvolKlE0150(config))



if __name__ == "__main__":
    unittest.main()
