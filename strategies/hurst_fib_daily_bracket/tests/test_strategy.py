import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hurst_fib_daily_bracket import HurstFibDailyBracket, HurstFibDailyBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HurstFibDailyBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HurstFibDailyBracket(config)
        self.assertEqual(strategy.config.hurst_length, 50)


if __name__ == "__main__":
    unittest.main()
