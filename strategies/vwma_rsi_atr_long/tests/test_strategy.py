import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.vwma_rsi_atr_long import VwmaRsiAtrLong, VwmaRsiAtrLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = VwmaRsiAtrLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = VwmaRsiAtrLong(config)
        self.assertEqual(strategy.config.vwma_length, 33)


if __name__ == "__main__":
    unittest.main()
