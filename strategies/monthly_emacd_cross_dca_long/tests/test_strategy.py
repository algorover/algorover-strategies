import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.monthly_emacd_cross_dca_long import (
    MonthlyEmacdCrossDcaLong,
    MonthlyEmacdCrossDcaLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    spread = close * 0.005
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
        config = MonthlyEmacdCrossDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MonthlyEmacdCrossDcaLong(config)
        self.assertEqual(strategy.config.bars_per_entry, 240)

    def test_advance_numeric_path(self) -> None:
        config = MonthlyEmacdCrossDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ema_fast=3,
            ema_slow=5,
            emacd_signal=3,
            bars_per_entry=5,
        )
        strategy = MonthlyEmacdCrossDcaLong(config)
        price = 35000.0
        for index in range(30):
            entry_sig, month_exit = strategy._advance(_make_bar(price, index=index), trade=True)
            self.assertIsInstance(entry_sig, bool)
            self.assertIsInstance(month_exit, bool)
            price += 20.0


if __name__ == "__main__":
    unittest.main()
