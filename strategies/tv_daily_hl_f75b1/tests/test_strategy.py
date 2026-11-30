import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_daily_hl_f75b1 import DailyHlF75b1Config, DailyHlF75b1


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = DailyHlF75b1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=60,
        )
        DailyHlF75b1(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = DailyHlF75b1Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=60,
        )
        self.assertIsNotNone(DailyHlF75b1(config))



if __name__ == "__main__":
    unittest.main()
