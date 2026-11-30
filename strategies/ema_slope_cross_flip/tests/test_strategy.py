import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_slope_cross_flip import EmaSlopeCrossFlip, EmaSlopeCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaSlopeCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaSlopeCrossFlip(config)
        self.assertEqual(strategy.config.ema_slow_length, 20)


if __name__ == "__main__":
    unittest.main()
