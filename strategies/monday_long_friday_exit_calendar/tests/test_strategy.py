import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.monday_long_friday_exit_calendar import (
    MondayLongFridayExitCalendar,
    MondayLongFridayExitCalendarConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, when: datetime) -> Bar:
    ts = int(when.timestamp() * 1_000_000_000)
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MondayLongFridayExitCalendarConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertTrue(config.long_only)

    def test_advance_smoke(self):
        strategy = MondayLongFridayExitCalendar(
            MondayLongFridayExitCalendarConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                from_year=2020,
            ),
        )
        start = datetime(2024, 1, 1, 12, tzinfo=timezone.utc)
        for i in range(24):
            when = start.replace(hour=(start.hour + i) % 24)
            strategy._advance(_bar(50000.0 + i, when), trade=False)


if __name__ == "__main__":
    unittest.main()
