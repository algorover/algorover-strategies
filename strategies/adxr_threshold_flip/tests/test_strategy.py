import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AggregationSource, BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adxr_threshold_flip import AdxrThresholdFlip, AdxrThresholdFlipConfig


class AdxrThresholdFlipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AdxrThresholdFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = AdxrThresholdFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.adxr_signal_low, 13.0)
        self.assertEqual(self.config.adxr_signal_high, 45.0)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        ts = 1_700_000_000_000_000_000
        for i in range(60):
            close = 100.0 + i * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close:.2f}"),
                high=Price.from_str(f"{close + 2:.2f}"),
                low=Price.from_str(f"{close - 2:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=ts + i * 3_600_000_000_000,
                ts_init=ts + i * 3_600_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
            if i >= 40:
                self.assertIn(result, (-1, 0, 1, None))
        self.assertTrue(self.strategy._adx.initialized)


if __name__ == "__main__":
    unittest.main()
