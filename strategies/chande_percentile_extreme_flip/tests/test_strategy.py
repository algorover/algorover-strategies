import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chande_percentile_extreme_flip import (
    ChandePercentileExtremeFlip,
    ChandePercentileExtremeFlipConfig,
)
from strategies.chande_percentile_extreme_flip.strategy import percentile_nearest_rank


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ChandePercentileExtremeFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        ChandePercentileExtremeFlip(config)

    def test_percentile_nearest_rank(self):
        values = (1.0, 2.0, 3.0, 4.0, 5.0)
        self.assertEqual(percentile_nearest_rank(values, 1.0), 1.0)
        self.assertEqual(percentile_nearest_rank(values, 99.0), 5.0)

    def test_advance_path(self):
        config = ChandePercentileExtremeFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            chande_length=5,
            lookback_length=20,
            warmup_days=5,
        )
        strategy = ChandePercentileExtremeFlip(config)
        bar_type = config.bar_type
        for i in range(40):
            close = 100.0 + (i % 9) - 4.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.3:.2f}"),
                high=Price.from_str(f"{close + 0.6:.2f}"),
                low=Price.from_str(f"{close - 0.6:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
