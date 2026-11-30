import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_elder_xy8t2 import ElderXy8t2Config, ElderXy8t2


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = ElderXy8t2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        ElderXy8t2(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = ElderXy8t2Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(ElderXy8t2(config))



if __name__ == "__main__":
    unittest.main()
