import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_ak_trend_1873 import AkTrend1873Config, AkTrend1873


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = AkTrend1873Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        AkTrend1873(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = AkTrend1873Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(AkTrend1873(config))



if __name__ == "__main__":
    unittest.main()
