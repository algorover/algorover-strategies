import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candlestick_pattern_select_flip import (
    CandlestickPatternSelectFlip,
    CandlestickPatternSelectFlipConfig,
)
from strategies.candlestick_pattern_select_flip.strategy import (
    OhlcBar,
    detect_selected_pattern,
)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = CandlestickPatternSelectFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = CandlestickPatternSelectFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.pattern, "bullish_engulfing")

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(6):
            close += 50.0
            bar = Bar(
                bar_type=self.bar_type,
                open=Price.from_str(f"{close - 30:.1f}"),
                high=Price.from_str(f"{close + 20:.1f}"),
                low=Price.from_str(f"{close - 40:.1f}"),
                close=Price.from_str(f"{close:.1f}"),
                volume=Quantity.from_str("5"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            self.strategy._append_bar(bar)
        bullish, bearish = detect_selected_pattern(
            list(self.strategy._bars),
            "bullish_engulfing",
        )
        self.assertIsInstance(bullish, bool)
        self.assertIsInstance(bearish, bool)

    def test_bullish_engulfing_detected(self) -> None:
        bars = [
            OhlcBar(open=100.0, high=101.0, low=99.0, close=99.5),
            OhlcBar(open=99.0, high=102.0, low=98.0, close=101.0),
        ]
        bullish, bearish = detect_selected_pattern(bars, "bullish_engulfing")
        self.assertTrue(bullish)
        self.assertFalse(bearish)


if __name__ == "__main__":
    unittest.main()
