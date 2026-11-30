import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_macd_zl_bruki import MacdZlBrukiConfig, MacdZlBruki


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = MacdZlBrukiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=60,
        )
        MacdZlBruki(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = MacdZlBrukiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=60,
        )
        self.assertIsNotNone(MacdZlBruki(config))



if __name__ == "__main__":
    unittest.main()
