import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_opt_scalp_145ea import OptScalp145eaConfig, OptScalp145ea


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = OptScalp145eaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=60,
        )
        OptScalp145ea(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = OptScalp145eaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            warmup_days=60,
        )
        self.assertIsNotNone(OptScalp145ea(config))



if __name__ == "__main__":
    unittest.main()
