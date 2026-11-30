import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candlestick_pattern_breakeven_bracket import (
    CandlestickPatternBreakevenBracket,
    CandlestickPatternBreakevenBracketConfig,
)


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.strategy = CandlestickPatternBreakevenBracket(
            CandlestickPatternBreakevenBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                ma_period=5,
                warmup_days=5,
            ),
        )

    def test_config_constructs(self) -> None:
        self.assertEqual(self.strategy.config.stop_loss_ticks, 10)

    def test_advance_numeric_path(self) -> None:
        closes = [100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0, 93.0]
        for index, close in enumerate(closes):
            bar = _bar(
                self.bar_type,
                close + 0.5,
                close + 1.0,
                close - 1.0,
                close,
                index,
            )
            up, down = self.strategy._advance(bar, trade=True)
            self.assertIsInstance(up, bool)
            self.assertIsInstance(down, bool)


if __name__ == "__main__":
    unittest.main()
