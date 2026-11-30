import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_hl_ema_cmf_breakout_flip import (
    DailyHlEmaCmfBreakoutFlip,
    DailyHlEmaCmfBreakoutFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, high: float | None = None, low: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    hi = high if high is not None else close + 50.0
    lo = low if low is not None else close - 50.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyHlEmaCmfBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyHlEmaCmfBreakoutFlip(config)
        self.assertEqual(strategy.config.ema_length, 24)

    def test_hourly_source_builds_internal_daily_bars(self):
        strategy = DailyHlEmaCmfBreakoutFlip(DailyHlEmaCmfBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=BAR_TYPE,
        ))
        self.assertTrue(strategy.daily_composite_bar_type.is_internally_aggregated())
        self.assertEqual(strategy.daily_composite_bar_type.composite(), BAR_TYPE)
        bar = _make_bar(100000, index=24)
        daily = Bar(strategy.daily_bar_type, bar.open, bar.high, bar.low, bar.close,
                    bar.volume, bar.ts_event, bar.ts_init)
        self.assertTrue(strategy._is_daily_bar(daily))

    def test_advance_warmup_path(self):
        config = DailyHlEmaCmfBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyHlEmaCmfBreakoutFlip(config)
        strategy._prev_daily_high = 100000.0
        strategy._prev_daily_low = 99000.0
        price = 100000.0
        for index in range(1, 30):
            wobble = (index % 4) * 10.0
            strategy._advance(
                _make_bar(price + wobble, index=index, high=price + wobble + 30, low=price + wobble - 30),
                trade=False,
            )
        result = strategy._advance(
            _make_bar(price + 200, index=30, high=price + 250, low=price + 150),
            trade=False,
        )
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
