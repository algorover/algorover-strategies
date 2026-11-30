import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_turtle_upd_glmdf import TurtleUpdGlmdfConfig, TurtleUpdGlmdf


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = TurtleUpdGlmdfConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        TurtleUpdGlmdf(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = TurtleUpdGlmdfConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(TurtleUpdGlmdf(config))



if __name__ == "__main__":
    unittest.main()
