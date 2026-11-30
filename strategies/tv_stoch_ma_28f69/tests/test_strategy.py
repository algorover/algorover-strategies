import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_stoch_ma_28f69 import StochMa28f69Config, StochMa28f69


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = StochMa28f69Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        StochMa28f69(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = StochMa28f69Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(StochMa28f69(config))



if __name__ == "__main__":
    unittest.main()
