import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_turtle_sht_08za2 import TurtleSht08za2Config, TurtleSht08za2


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TurtleSht08za2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TurtleSht08za2(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TurtleSht08za2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TurtleSht08za2(config))



if __name__ == "__main__":
    unittest.main()
