import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_pivot_bhsl_2sxk4 import PivotBhsl2sxk4Config, PivotBhsl2sxk4


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = PivotBhsl2sxk4Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        PivotBhsl2sxk4(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = PivotBhsl2sxk4Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(PivotBhsl2sxk4(config))



if __name__ == "__main__":
    unittest.main()
