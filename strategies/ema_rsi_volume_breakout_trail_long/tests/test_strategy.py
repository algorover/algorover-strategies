import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_volume_breakout_trail_long import (
    EmaRsiVolumeBreakoutTrailLong,
    EmaRsiVolumeBreakoutTrailLongConfig,
)


def _bar(
    bar_type: BarType,
    high: float,
    low: float,
    close: float,
    volume: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = EmaRsiVolumeBreakoutTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=5,
            ema_slow_length=10,
            rsi_length=5,
            volume_avg_length=10,
            atr_length=5,
        )
        self.strategy = EmaRsiVolumeBreakoutTrailLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.volume_mult, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(35):
            close += 300.0 if index % 2 else -100.0
            bar = _bar(
                self.bar_type,
                high=close + 400.0,
                low=close - 400.0,
                close=close,
                volume=500.0 + index * 20.0,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 30:
                self.assertIsInstance(result, bool)


if __name__ == "__main__":
    unittest.main()
