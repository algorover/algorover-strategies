import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.anti_rsi_zone_reversal import AntiRsiZoneReversal, AntiRsiZoneReversalConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AntiRsiZoneReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )
        strategy = AntiRsiZoneReversal(config)
        self.assertEqual(strategy.config.rsi_limit, 25.0)


if __name__ == "__main__":
    unittest.main()
