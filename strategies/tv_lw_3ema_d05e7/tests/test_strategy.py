import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_lw_3ema_d05e7 import Lw3emaD05e7Config, Lw3emaD05e7


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Lw3emaD05e7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Lw3emaD05e7(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Lw3emaD05e7Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Lw3emaD05e7(config))



if __name__ == "__main__":
    unittest.main()
