import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chart_pattern_breakout_atr_bracket_flip import (
    ChartPatternBreakoutAtrBracketFlip,
    ChartPatternBreakoutAtrBracketFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 120:.2f}"),
        low=Price.from_str(f"{close - 120:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ChartPatternBreakoutAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ChartPatternBreakoutAtrBracketFlip(config)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.atr_stop_mult, 1.5)

    def test_advance_synthetic_bars(self) -> None:
        config = ChartPatternBreakoutAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ChartPatternBreakoutAtrBracketFlip(config)
        day_ns = 86_400_000_000_000
        for i in range(30):
            strategy._advance(_bar(50000.0 + (i % 7) * 40.0, (i + 1) * day_ns), trade=False)


if __name__ == "__main__":
    unittest.main()
