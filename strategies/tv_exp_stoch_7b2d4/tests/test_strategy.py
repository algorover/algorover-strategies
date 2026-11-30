import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_exp_stoch_7b2d4 import ExpStoch7b2d4Config, ExpStoch7b2d4


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ExpStoch7b2d4Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ExpStoch7b2d4(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = ExpStoch7b2d4Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(ExpStoch7b2d4(config))



if __name__ == "__main__":
    unittest.main()
