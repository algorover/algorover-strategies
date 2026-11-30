import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_ma_obv_trend_long import DailyMaObvTrendLong, DailyMaObvTrendLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyMaObvTrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailyMaObvTrendLong(config)
        self.assertEqual(strategy.config.obv_ema_length, 13)

    def test_advance_synthetic_bars(self):
        config = DailyMaObvTrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_fast=5,
            wma_mid=5,
            wma_slow=5,
            obv_ema_length=5,
            warmup_days=20,
        )
        strategy = DailyMaObvTrendLong(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 100.0 + i * 0.6
            strategy._advance(
                Bar(
                    bar_type=bar_type,
                    open=Price.from_str(f"{price:.2f}"),
                    high=Price.from_str(f"{price + 1:.2f}"),
                    low=Price.from_str(f"{price - 1:.2f}"),
                    close=Price.from_str(f"{price + 0.2:.2f}"),
                    volume=Quantity.from_str("10.0"),
                    ts_event=i + 1,
                    ts_init=i + 1,
                ),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()
