import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.jma_trend_color_filter import JmaTrendColorFilter, JmaTrendColorFilterConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = JmaTrendColorFilterConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = JmaTrendColorFilter(config)
        self.assertEqual(strategy.config.slow_jma_period, 200)


if __name__ == "__main__":
    unittest.main()
