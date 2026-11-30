import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.golden_ema_macd_monthly_dca_long.strategy import long_condition
from strategies.golden_ema_macd_monthly_dca_long.strategy import monthly_add_due
from strategies.golden_ema_macd_monthly_dca_long import GoldenEmaMacdMonthlyDcaLong, GoldenEmaMacdMonthlyDcaLongConfig


class PackageTests(unittest.TestCase):
    def test_long_condition_requires_non_decreasing_distance_and_non_positive_macd(self):
        self.assertFalse(
            long_condition(close=101.0, ema=100.0, prev_distance=None, macd=-0.1, max_distance=50000.0),
        )
        self.assertTrue(
            long_condition(close=101.0, ema=100.0, prev_distance=0.5, macd=-0.1, max_distance=50000.0),
        )
        self.assertFalse(
            long_condition(close=101.0, ema=100.0, prev_distance=1.5, macd=-0.1, max_distance=50000.0),
        )
        self.assertFalse(
            long_condition(close=101.0, ema=100.0, prev_distance=0.5, macd=0.1, max_distance=50000.0),
        )

    def test_monthly_add_due_advances_calendar(self):
        self.assertTrue(
            monthly_add_due(
                has_position=True,
                long_active=True,
                bar_month=3,
                bar_year=2024,
                last_month=2,
                last_year=2024,
            ),
        )
        self.assertFalse(
            monthly_add_due(
                has_position=True,
                long_active=True,
                bar_month=2,
                bar_year=2024,
                last_month=2,
                last_year=2024,
            ),
        )

    def test_config_constructs(self):
        config = GoldenEmaMacdMonthlyDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = GoldenEmaMacdMonthlyDcaLong(config)
        self.assertEqual(strategy.config.ema_length, 200)

    def test_advance_synthetic_bars(self):
        config = GoldenEmaMacdMonthlyDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_length=5,
            macd_fast=3,
            macd_slow=5,
            warmup_days=30,
        )
        strategy = GoldenEmaMacdMonthlyDcaLong(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 100.0 + i * 0.1
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 0.5:.2f}"),
                low=Price.from_str(f"{price - 0.5:.2f}"),
                close=Price.from_str(f"{price:.2f}"),
                volume=Quantity.from_str("8.0"),
                ts_event=(i + 1) * 86_400_000_000_000,
                ts_init=(i + 1) * 86_400_000_000_000,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
