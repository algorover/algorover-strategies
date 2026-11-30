import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.crsi_ma_band_long import CrsiMaBandLong, CrsiMaBandLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CrsiMaBandLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = CrsiMaBandLong(config)
        self.assertEqual(strategy.config.entry_band, 40.0)


if __name__ == "__main__":
    unittest.main()
