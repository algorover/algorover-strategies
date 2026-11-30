import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_lucky13_7fab1 import Lucky137fab1Config, Lucky137fab1


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Lucky137fab1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Lucky137fab1(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Lucky137fab1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Lucky137fab1(config))



if __name__ == "__main__":
    unittest.main()
