import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candle_streak_count_bracket_flip import (
    CandleStreakCountBracketFlip,
    CandleStreakCountBracketFlipConfig,
)


def _bar(bar_type: BarType, open_: float, close: float, ts: int) -> Bar:
    high = max(open_, close) + 10.0
    low = min(open_, close) - 10.0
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = CandleStreakCountBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bar_counter=3,
        )
        self.strategy = CandleStreakCountBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.bar_counter, 3)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(20):
            if index % 2 == 0:
                bar = _bar(self.bar_type, close - 50.0, close, index)
            else:
                close -= 100.0
                bar = _bar(self.bar_type, close + 50.0, close, index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
