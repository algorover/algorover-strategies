import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma30_200_cross_bracket import Sma30200CrossBracket, Sma30200CrossBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Sma30200CrossBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Sma30200CrossBracket(config)
        self.assertEqual(strategy.config.fast_length, 30)


if __name__ == "__main__":
    unittest.main()
