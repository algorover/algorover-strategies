import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ao_rsi_daily_uptrend_long import AoRsiDailyUptrendLong, AoRsiDailyUptrendLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AoRsiDailyUptrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AoRsiDailyUptrendLong(config)
        self.assertEqual(strategy.config.daily_bar_spec, "1-DAY-LAST-EXTERNAL")

    def test_advance_synthetic_bars(self):
        config = AoRsiDailyUptrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            warmup_days=10,
        )
        strategy = AoRsiDailyUptrendLong(config)
        hourly = config.bar_type
        daily = strategy.daily_bar_type
        for i in range(50):
            price = 100.0 + i * 0.4
            hourly_bar = Bar(
                bar_type=hourly,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 1:.2f}"),
                low=Price.from_str(f"{price - 1:.2f}"),
                close=Price.from_str(f"{price + 0.2:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(hourly_bar, trade=False)
        for j in range(25):
            dprice = 100.0 + j
            daily_bar = Bar(
                bar_type=daily,
                open=Price.from_str(f"{dprice:.2f}"),
                high=Price.from_str(f"{dprice + 2:.2f}"),
                low=Price.from_str(f"{dprice - 2:.2f}"),
                close=Price.from_str(f"{dprice + 1:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=1000 + j + 1,
                ts_init=1000 + j + 1,
            )
            strategy._daily.update(daily_bar.close.as_double())


if __name__ == "__main__":
    unittest.main()
