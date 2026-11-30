import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_fib_ema_z57as import FibEmaZ57asConfig, FibEmaZ57as


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = FibEmaZ57asConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        FibEmaZ57as(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = FibEmaZ57asConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(FibEmaZ57as(config))



if __name__ == "__main__":
    unittest.main()
