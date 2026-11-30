import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_below_zero_cross_flip import MacdBelowZeroCrossFlip
from strategies.macd_below_zero_cross_flip import MacdBelowZeroCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MacdBelowZeroCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MacdBelowZeroCrossFlip(config)
        self.assertEqual(strategy.config.macd_fast_length, 12)


if __name__ == "__main__":
    unittest.main()
