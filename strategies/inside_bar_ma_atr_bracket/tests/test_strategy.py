import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.inside_bar_ma_atr_bracket import InsideBarMaAtrBracket, InsideBarMaAtrBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = InsideBarMaAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        strategy = InsideBarMaAtrBracket(config)
        self.assertEqual(strategy.config.inside_bars, 1)


if __name__ == "__main__":
    unittest.main()
