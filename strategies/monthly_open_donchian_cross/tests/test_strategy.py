import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.monthly_open_donchian_cross import (
    MonthlyOpenDonchianCross,
    MonthlyOpenDonchianCrossConfig,
)


def _bar(close: float, ts: int, *, open_px: float | None = None) -> Bar:
    open_px = close - 0.5 if open_px is None else open_px
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 2:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MonthlyOpenDonchianCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MonthlyOpenDonchianCross(config)
        self.assertEqual(strategy.config.channel_length, 21)

    def test_advance_synthetic_bars(self):
        config = MonthlyOpenDonchianCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            channel_length=5,
        )
        strategy = MonthlyOpenDonchianCross(config)
        base = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        for i in range(30):
            result = strategy._advance(_bar(100.0 + i * 0.5, base + i * 3_600_000_000_000), trade=False)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
