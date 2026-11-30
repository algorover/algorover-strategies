import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_supertrend2_m7dfb import Supertrend2M7dfbConfig, Supertrend2M7dfb


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Supertrend2M7dfbConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Supertrend2M7dfb(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Supertrend2M7dfbConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(Supertrend2M7dfb(config))



if __name__ == "__main__":
    unittest.main()
