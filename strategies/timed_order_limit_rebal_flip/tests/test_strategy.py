import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.timed_order_limit_rebal_flip import TimedOrderLimitRebalFlip, TimedOrderLimitRebalFlipConfig
from strategies.timed_order_limit_rebal_flip.strategy import is_execution_time


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = TimedOrderLimitRebalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = TimedOrderLimitRebalFlip(config)
        self.assertEqual(strategy.config.limit_discount_pct, 1.0)

    def test_execution_time_match(self):
        ts = 1_695_171_600_000_000_000  # 2023-09-20 01:00:00 UTC
        self.assertTrue(is_execution_time(ts, 1, 0))
        self.assertFalse(is_execution_time(ts, 2, 0))

    def test_advance_bars_without_exception(self):
        config = TimedOrderLimitRebalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            warmup_days=1,
        )
        strategy = TimedOrderLimitRebalFlip(config)
        bar_type = config.bar_type
        for i in range(12):
            hour = 1 if i == 5 else 10
            ts = 1_692_566_400_000_000_000 + i * 3_600_000_000_000
            if hour == 1:
                ts = 1_692_588_000_000_000_000 + i * 86_400_000_000_000
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str("100.0"),
                high=Price.from_str("101.0"),
                low=Price.from_str("99.0"),
                close=Price.from_str("100.5"),
                volume=Quantity.from_str("10"),
                ts_event=ts,
                ts_init=ts,
            )
            strategy.on_bar(bar)


if __name__ == "__main__":
    unittest.main()
