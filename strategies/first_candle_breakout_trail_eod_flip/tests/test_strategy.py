import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.first_candle_breakout_trail_eod_flip import (
    FirstCandleBreakoutTrailEodFlip,
    FirstCandleBreakoutTrailEodFlipConfig,
)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FirstCandleBreakoutTrailEodFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.strategy = FirstCandleBreakoutTrailEodFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.trail_stop_multiplier, 1.5)

    def test_advance_numeric_path(self) -> None:
        bar_type = self.config.bar_type
        base = datetime(2026, 1, 2, 9, 15, tzinfo=timezone.utc)
        close = 70000.0
        for index in range(20):
            ts = int((base.timestamp() + index * 60) * 1_000_000_000)
            close += 50.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 10:.2f}"),
                high=Price.from_str(f"{close + 20:.2f}"),
                low=Price.from_str(f"{close - 20:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=ts,
                ts_init=ts,
            )
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
