import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_fib_pullback_short import (
    EmaCrossFibPullbackShort,
    EmaCrossFibPullbackShortConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, step: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += step * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaCrossFibPullbackShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_length=3,
            mid_ema_length=5,
            slow_sma_length=7,
            lookback_bars=10,
            lag_bars=3,
        )
        strategy = EmaCrossFibPullbackShort(config)
        self.assertEqual(strategy.config.fib_entry_mult, 1.27)

    def test_advance_warmup_path(self):
        config = EmaCrossFibPullbackShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_length=3,
            mid_ema_length=5,
            slow_sma_length=7,
            lookback_bars=10,
            lag_bars=3,
            warmup_days=5,
        )
        strategy = EmaCrossFibPullbackShort(config)
        price = 100.0
        for step in range(20):
            price += 0.5
            strategy._advance(price, trade=False)
        result = strategy._advance(price + 1.0, trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
