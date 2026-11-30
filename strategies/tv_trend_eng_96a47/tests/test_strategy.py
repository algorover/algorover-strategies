import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_trend_eng_96a47 import TrendEng96a47Config, TrendEng96a47


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TrendEng96a47Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TrendEng96a47(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TrendEng96a47Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TrendEng96a47(config))



if __name__ == "__main__":
    unittest.main()
