import unittest
from datetime import datetime, timedelta, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_ema_cross_dca_close_long import (
    DailyEmaCrossDcaCloseLong,
    DailyEmaCrossDcaCloseLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyEmaCrossDcaCloseLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        DailyEmaCrossDcaCloseLong(config)

    def test_advance_path(self):
        strategy = DailyEmaCrossDcaCloseLong(
            DailyEmaCrossDcaCloseLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                ema_periods=(3, 5),
                daily_investment_usd=100.0,
                enable_sell=False,
            )
        )
        bar_type = strategy.config.bar_type
        base = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for offset in range(15):
            day = base + timedelta(days=offset)
            ts = int(day.timestamp() * 1_000_000_000)
            close = 100.0 + offset
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 1:.2f}"),
                high=Price.from_str(f"{close + 1:.2f}"),
                low=Price.from_str(f"{close - 1:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=ts,
                ts_init=ts,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
