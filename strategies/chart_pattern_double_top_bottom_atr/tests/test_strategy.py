import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chart_pattern_double_top_bottom_atr import (
    ChartPatternDoubleTopBottomAtr,
    ChartPatternDoubleTopBottomAtrConfig,
)


def _bar(
    bar_type: BarType,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ChartPatternDoubleTopBottomAtrConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            atr_length=5,
            warmup_days=30,
        )
        self.strategy = ChartPatternDoubleTopBottomAtr(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_stop_mult, 1.5)

    def test_advance_numeric_path(self) -> None:
        highs = [110.0, 120.0, 100.0, 115.0, 105.0, 118.0, 102.0, 112.0, 108.0, 125.0]
        lows = [95.0, 105.0, 90.0, 100.0, 92.0, 103.0, 88.0, 98.0, 94.0, 110.0]
        closes = [100.0, 112.0, 95.0, 108.0, 98.0, 110.0, 93.0, 105.0, 101.0, 120.0]
        opens = [99.0, 111.0, 94.0, 107.0, 97.0, 109.0, 92.0, 104.0, 100.0, 115.0]
        last = None
        for index in range(len(highs)):
            last = self.strategy._advance(
                _bar(
                    self.bar_type,
                    open_=opens[index],
                    high=highs[index],
                    low=lows[index],
                    close=closes[index],
                    ts=index,
                ),
                trade=False,
            )
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
