import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_close_diff_stance_flip import (
    DailyCloseDiffStanceFlip,
    DailyCloseDiffStanceFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, day_offset: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += day_offset * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyCloseDiffStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyCloseDiffStanceFlip(config)
        self.assertEqual(strategy.config.threshold, 0.0)

    def test_advance_warmup_path(self):
        config = DailyCloseDiffStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyCloseDiffStanceFlip(config)
        price = 100000.0
        for day in range(6):
            strategy._advance(_make_bar(price + day * 100, day_offset=day), trade=False)
        strategy._advance(_make_bar(price + 700, day_offset=6), trade=False)
        self.assertTrue(strategy._buying)


if __name__ == "__main__":
    unittest.main()
