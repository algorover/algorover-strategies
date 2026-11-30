import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_fib_retrace_multi_long import DailyFibRetraceMultiLong, DailyFibRetraceMultiLongConfig

HOUR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
DAY_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _hour_bar(close: float, index: int) -> Bar:
    ts = int(datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=HOUR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _day_bar(high: float, low: float, index: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    mid = (high + low) / 2.0
    px = Price.from_str(f"{mid:.2f}")
    return Bar(
        bar_type=DAY_TYPE,
        open=px,
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=px,
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyFibRetraceMultiLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=HOUR_TYPE,
            daily_bar_type=DAY_TYPE,
        )
        self.assertEqual(DailyFibRetraceMultiLong(config).config.session_start_minute, 15)

    def test_advance_smoke(self):
        strategy = DailyFibRetraceMultiLong(
            DailyFibRetraceMultiLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=HOUR_TYPE,
                daily_bar_type=DAY_TYPE,
            ),
        )
        for i in range(5):
            strategy._ingest_daily(_day_bar(52000.0 + i * 100, 48000.0 + i * 100, i))
        for i in range(10):
            strategy._advance(_hour_bar(50000.0 + i * 10, i), trade=False)


if __name__ == "__main__":
    unittest.main()
