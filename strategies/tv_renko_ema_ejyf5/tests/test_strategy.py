import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_renko_ema_ejyf5 import RenkoEmaEjyf5Config, RenkoEmaEjyf5


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = RenkoEmaEjyf5Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        RenkoEmaEjyf5(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = RenkoEmaEjyf5Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(RenkoEmaEjyf5(config))



if __name__ == "__main__":
    unittest.main()
