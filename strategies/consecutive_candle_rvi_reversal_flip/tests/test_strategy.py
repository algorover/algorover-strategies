import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.consecutive_candle_rvi_reversal_flip import (
    ConsecutiveCandleRviReversalFlip,
    ConsecutiveCandleRviReversalFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL")
        self.config = ConsecutiveCandleRviReversalFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            rvi_period=8,
            min_body_pct=0.001,
        )
        self.strategy = ConsecutiveCandleRviReversalFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.rvi_period, 8)

    def test_advance_numeric_path(self) -> None:
        close = 100000.0
        for index in range(40):
            open_ = close + 500.0
            close = open_ - 1000.0
            high = max(open_, close) + 200.0
            low = min(open_, close) - 200.0
            bar = _bar(self.bar_type, open_, high, low, close, index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
