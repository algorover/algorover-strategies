import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hv_percentile_timing_long import HvPercentileTimingLong, HvPercentileTimingLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HvPercentileTimingLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = HvPercentileTimingLong(config)
        self.assertEqual(strategy.config.lookback_period, 100)


if __name__ == "__main__":
    unittest.main()
