import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.daily_atr_supertrend_cross_flip import (
    DailyAtrSupertrendCrossFlip,
    DailyAtrSupertrendCrossFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyAtrSupertrendCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailyAtrSupertrendCrossFlip(config)
        self.assertEqual(strategy.config.st_period, 50)


if __name__ == "__main__":
    unittest.main()
