import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma3_19_trend_profit_exit_long import (
    Sma319TrendProfitExitLong,
    Sma319TrendProfitExitLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Sma319TrendProfitExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Sma319TrendProfitExitLong(config)
        self.assertEqual(strategy.config.short_length, 3)

    def test_advance_synthetic_bars(self):
        config = Sma319TrendProfitExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            short_length=3,
            long_length=5,
            trend_length=8,
            warmup_days=10,
        )
        strategy = Sma319TrendProfitExitLong(config)
        bar_type = config.bar_type
        for i in range(300):
            price = 100.0 + i * 0.2
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 1:.2f}"),
                low=Price.from_str(f"{price - 1:.2f}"),
                close=Price.from_str(f"{price + 0.1:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            long_sig, exit_sig = strategy._advance(bar.close.as_double(), trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(exit_sig, bool)


if __name__ == "__main__":
    unittest.main()
