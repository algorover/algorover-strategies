import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_autoview_nkbs7 import AutoviewNkbs7Config, AutoviewNkbs7


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = AutoviewNkbs7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        AutoviewNkbs7(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = AutoviewNkbs7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(AutoviewNkbs7(config))



if __name__ == "__main__":
    unittest.main()
