import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.consecutive_down_up_reversal_long import (
    ConsecutiveDownUpReversalLong,
    ConsecutiveDownUpReversalLongConfig,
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ConsecutiveDownUpReversalLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            consecutive_bars_down=2,
            consecutive_bars_up=2,
            atr_length=3,
        )
        self.strategy = ConsecutiveDownUpReversalLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.consecutive_bars_up, 2)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(30):
            close += (-1.0) ** index
            open_ = close - 0.5
            high = max(open_, close) + 1.0
            low = min(open_, close) - 1.0
            bar = _bar(self.bar_type, open_, high, low, close, index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
