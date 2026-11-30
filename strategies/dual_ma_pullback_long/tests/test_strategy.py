import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_pullback_long import DualMaPullbackLong, DualMaPullbackLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DualMaPullbackLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DualMaPullbackLong(config)
        self.assertEqual(strategy.config.ma_long_length, 200)


if __name__ == "__main__":
    unittest.main()
