import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema20_50_daily_cross_flip import Ema2050DailyCrossFlip, Ema2050DailyCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Ema2050DailyCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema2050DailyCrossFlip(config)
        self.assertEqual(strategy.config.ema_short_length, 20)


if __name__ == "__main__":
    unittest.main()
