import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.fisher_wma_obv_rsi_trend import FisherWmaObvRsiTrend, FisherWmaObvRsiTrendConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FisherWmaObvRsiTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = FisherWmaObvRsiTrend(config)
        self.assertEqual(strategy.config.fisher_length, 10)


if __name__ == "__main__":
    unittest.main()
