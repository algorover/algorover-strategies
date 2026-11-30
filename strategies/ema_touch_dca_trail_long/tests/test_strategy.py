import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_touch_dca_trail_long import EmaTouchDcaTrailLong, EmaTouchDcaTrailLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaTouchDcaTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaTouchDcaTrailLong(config)
        self.assertEqual(len(strategy.config.ema_periods), 6)


if __name__ == "__main__":
    unittest.main()
