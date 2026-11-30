import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_ema_atr_volume_penetration_long import (
    DailyEmaAtrVolumePenetrationLong,
    DailyEmaAtrVolumePenetrationLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(open_px: float, close: float, ts: int, volume: int = 1000) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 50:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyEmaAtrVolumePenetrationLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyEmaAtrVolumePenetrationLong(config)
        self.assertEqual(strategy.config.ema_slow, 100)

    def test_advance_synthetic_bars(self):
        config = DailyEmaAtrVolumePenetrationLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DailyEmaAtrVolumePenetrationLong(config)
        price = 50000.0
        for i in range(160):
            px = price + i * 20.0
            strategy._advance(_bar(px - 5.0, px, i + 1, volume=1000 + i), trade=False)
        result = strategy._advance(_bar(price + 3200.0, price + 3250.0, 161), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
