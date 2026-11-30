import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.consolidation_zone_breakout import ConsolidationZoneBreakout, ConsolidationZoneBreakoutConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ConsolidationZoneBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ConsolidationZoneBreakout(config)
        self.assertEqual(strategy.config.loopback_period, 10)


if __name__ == "__main__":
    unittest.main()
