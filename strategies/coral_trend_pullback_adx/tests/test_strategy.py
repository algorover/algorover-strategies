import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.coral_trend_pullback_adx import CoralTrendPullbackAdx, CoralTrendPullbackAdxConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CoralTrendPullbackAdxConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        strategy = CoralTrendPullbackAdx(config)
        self.assertEqual(strategy.config.coral_smooth, 25)


if __name__ == "__main__":
    unittest.main()
