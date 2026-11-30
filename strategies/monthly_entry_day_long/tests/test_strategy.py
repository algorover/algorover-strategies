import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.monthly_entry_day_long import MonthlyEntryDayLong, MonthlyEntryDayLongConfig


def _bar(bar_type: BarType, close: float, ts_ns: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MonthlyEntryDayLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            entry_day=26,
        )
        self.strategy = MonthlyEntryDayLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.entry_day, 26)

    def test_advance_detects_entry_day(self) -> None:
        dt = datetime(2024, 3, 26, 12, 0, tzinfo=timezone.utc)
        ts = int(dt.timestamp() * 1_000_000_000)
        is_entry, is_exit = self.strategy._advance(_bar(self.bar_type, 50000.0, ts), trade=True)
        self.assertTrue(is_entry)
        self.assertFalse(is_exit)


if __name__ == "__main__":
    unittest.main()
