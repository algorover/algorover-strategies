import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma30_60_trend600_asymmetric_flip import (
    Sma3060Trend600AsymmetricFlip,
    Sma3060Trend600AsymmetricFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 1:.1f}"),
        high=Price.from_str(f"{close + 2:.1f}"),
        low=Price.from_str(f"{close - 2:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma3060Trend600AsymmetricFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.fast_length, 30)
        self.assertEqual(config.slow_length, 60)
        self.assertEqual(config.trend_length, 600)
        self.assertGreaterEqual(config.warmup_days * 24, config.trend_length)

    def test_indicator_path_warms(self) -> None:
        config = Sma3060Trend600AsymmetricFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_length=3,
            slow_length=5,
            trend_length=8,
        )
        strategy = Sma3060Trend600AsymmetricFlip(config)
        for i in range(12):
            close = 50000.0 + math.sin(i / 2.0) * 50.0
            result = strategy._advance(_bar(close, i + 1), trade=False)
            self.assertIsNone(result)
        result = strategy._advance(_bar(50100.0, 13), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("long", result)


if __name__ == "__main__":
    unittest.main()
