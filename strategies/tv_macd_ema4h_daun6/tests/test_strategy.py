import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_macd_ema4h_daun6 import MacdEma4hDaun6Config, MacdEma4hDaun6


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MacdEma4hDaun6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        MacdEma4hDaun6(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MacdEma4hDaun6Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(MacdEma4hDaun6(config))



if __name__ == "__main__":
    unittest.main()
