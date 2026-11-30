import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.month_end_sma200_breakout_long import (
    MonthEndSma200BreakoutLong,
    MonthEndSma200BreakoutLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, day: int, month: int = 1) -> Bar:
    ts = int(datetime(2020, month, day, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    spread = close * 0.01
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MonthEndSma200BreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MonthEndSma200BreakoutLong(config)
        self.assertEqual(strategy.config.sma_length, 200)

    def test_advance_numeric_path(self) -> None:
        config = MonthEndSma200BreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            sma_length=5,
            signal_day=30,
        )
        strategy = MonthEndSma200BreakoutLong(config)
        price = 40000.0
        for day in range(1, 30):
            strategy._advance(_make_bar(price, day=day), trade=False)
            price += 100.0
        entry_sig, exit_sig = strategy._advance(_make_bar(price, day=30), trade=True)
        self.assertIsInstance(entry_sig, bool)
        self.assertIsInstance(exit_sig, bool)


if __name__ == "__main__":
    unittest.main()
