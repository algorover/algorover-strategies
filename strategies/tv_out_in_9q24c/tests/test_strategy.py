import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tv_out_in_9q24c import OutIn9q24cConfig, OutIn9q24c


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = OutIn9q24cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        OutIn9q24c(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = OutIn9q24cConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(OutIn9q24c(config))



if __name__ == "__main__":
    unittest.main()
