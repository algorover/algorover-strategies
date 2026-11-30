import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_pyramid_dip_long import EmaPyramidDipLong, EmaPyramidDipLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaPyramidDipLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaPyramidDipLong(config)
        self.assertEqual(strategy.config.pyramiding, 2)


if __name__ == "__main__":
    unittest.main()
