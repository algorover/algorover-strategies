import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.engulfing_bb_r_bracket_long import (
    EngulfingBbRBracketLong,
    EngulfingBbRBracketLongConfig,
)


def _bar(open_: float, high: float, low: float, close: float, volume: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.2f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EngulfingBbRBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EngulfingBbRBracketLong(config)
        self.assertEqual(strategy.config.bb_length, 40)
        self.assertEqual(strategy.config.min_volume, 1000000.0)
        self.assertEqual(strategy.config.reward_r_mult, 4.0)

    def test_advance_numeric_path(self) -> None:
        config = EngulfingBbRBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            bb_length=8,
            min_volume=1.0,
        )
        strategy = EngulfingBbRBracketLong(config)
        close = 50000.0
        last = None
        for index in range(40):
            close += 80.0 if index % 3 else -120.0
            open_ = close - 50.0 if index % 2 else close + 40.0
            high = max(open_, close) + 30.0
            low = min(open_, close) - 30.0
            last = strategy._advance(
                _bar(open_, high, low, close, 2_000_000.0, index + 1),
                trade=False,
            )
        self.assertIsNotNone(last)
        self.assertEqual(last[0], False)


if __name__ == "__main__":
    unittest.main()
