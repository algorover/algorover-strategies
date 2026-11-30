import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.chart_pattern_ma_cross import ChartPatternMaCross, ChartPatternMaCrossConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ChartPatternMaCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ChartPatternMaCross(config)
        self.assertEqual(strategy.config.warmup_days, 90)


if __name__ == "__main__":
    unittest.main()
