import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.fast_slow_ema_cross_flip import FastSlowEmaCrossFlip, FastSlowEmaCrossFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FastSlowEmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = FastSlowEmaCrossFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 8)


if __name__ == "__main__":
    unittest.main()
