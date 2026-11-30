import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_ema9_swing_stop_flip import (
    CloseEma9SwingStopFlip,
    CloseEma9SwingStopFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, step: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += step * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseEma9SwingStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseEma9SwingStopFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 7)

    def test_advance_warmup_path(self):
        config = CloseEma9SwingStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_length=3,
            swing_lookback=3,
            atr_length=3,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseEma9SwingStopFlip(config)
        price = 1000.0
        for step in range(10):
            price += 5.0
            strategy._advance(_bar(price, step), trade=False)
        result = strategy._advance(_bar(price + 10.0, 10), trade=True)
        self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
