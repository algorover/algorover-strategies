import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.aligned_ma_cumulative_hl_supertrend_flip import (
    AlignedMaCumulativeHlSupertrendFlip,
    AlignedMaCumulativeHlSupertrendFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AlignedMaCumulativeHlSupertrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AlignedMaCumulativeHlSupertrendFlip(config)
        self.assertEqual(strategy.config.high_low_period, 50)

    def test_advance_numeric_path(self) -> None:
        config = AlignedMaCumulativeHlSupertrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            high_low_period=20,
            lookback_period=5,
            warmup_days=30,
        )
        strategy = AlignedMaCumulativeHlSupertrendFlip(config)
        bar_type = config.bar_type
        bar_count = min(3000, int(config.warmup_days) * 24)
        close = 50000.0
        for index in range(bar_count):
            close += 12.0 if index % 6 else -8.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 10:.2f}"),
                high=Price.from_str(f"{close + 25:.2f}"),
                low=Price.from_str(f"{close - 25:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("8"),
                ts_event=(index + 1) * 3_600_000_000_000,
                ts_init=(index + 1) * 3_600_000_000_000,
            )
            strategy._advance(bar, trade=False)
        self.assertIsNotNone(strategy._supertrend.direction)


if __name__ == "__main__":
    unittest.main()
