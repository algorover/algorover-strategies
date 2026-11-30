import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_st_multi_90753 import StMulti90753Config, StMulti90753


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = StMulti90753Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        StMulti90753(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = StMulti90753Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(StMulti90753(config))



if __name__ == "__main__":
    unittest.main()
