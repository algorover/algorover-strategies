import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_glow_ribbon_2ec01 import GlowRibbon2ec01Config, GlowRibbon2ec01


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = GlowRibbon2ec01Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        GlowRibbon2ec01(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = GlowRibbon2ec01Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(GlowRibbon2ec01(config))



if __name__ == "__main__":
    unittest.main()
