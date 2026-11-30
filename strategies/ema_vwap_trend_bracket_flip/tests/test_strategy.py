import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_vwap_trend_bracket_flip import EmaVwapTrendBracketFlip, EmaVwapTrendBracketFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaVwapTrendBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_ema_length, 8)

    def test_advance_path(self):
        strategy = EmaVwapTrendBracketFlip(
            EmaVwapTrendBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                fast_ema_length=3,
                slow_ema_length=5,
                trend_ema_length=8,
            )
        )
        bar_type = strategy.config.bar_type
        base = 50000.0
        for i in range(30):
            close = base + (i % 5) * 200.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 100:.2f}"),
                low=Price.from_str(f"{close - 100:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=(i + 1) * 86_400_000_000_000,
                ts_init=(i + 1) * 86_400_000_000_000,
            )
            result = strategy._advance(bar, trade=True)
            self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
