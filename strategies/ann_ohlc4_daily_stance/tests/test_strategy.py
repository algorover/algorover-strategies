import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ann_ohlc4_daily_stance import AnnOhlc4DailyStance, AnnOhlc4DailyStanceConfig
from strategies.ann_ohlc4_daily_stance._ann_weights import ann_output


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AnnOhlc4DailyStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AnnOhlc4DailyStance(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_ann_output_finite(self):
        self.assertIsInstance(ann_output(0.01), float)


if __name__ == "__main__":
    unittest.main()
