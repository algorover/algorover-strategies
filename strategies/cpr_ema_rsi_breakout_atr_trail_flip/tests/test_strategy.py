import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cpr_ema_rsi_breakout_atr_trail_flip import (
    CprEmaRsiBreakoutAtrTrailFlip,
    CprEmaRsiBreakoutAtrTrailFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = CprEmaRsiBreakoutAtrTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_short_length=5,
            ema_long_length=10,
            rsi_length=5,
            atr_length=5,
        )
        self.strategy = CprEmaRsiBreakoutAtrTrailFlip(self.config)
        self.strategy._cpr.update(51000.0, 49000.0, 50000.0)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.breakout_buffer_pct, 0.001)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 60.0 if index % 2 else -30.0
            bar = _bar(self.bar_type, close + 80.0, close - 80.0, close, index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
