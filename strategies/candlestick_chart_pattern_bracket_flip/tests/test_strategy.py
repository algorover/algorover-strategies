import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.candlestick_chart_pattern_bracket_flip import (
    CandlestickChartPatternBracketFlip,
    CandlestickChartPatternBracketFlipConfig,
)
from strategies.candlestick_chart_pattern_bracket_flip.strategy import (
    OhlcBar,
    bracket_pcts_from_bar,
    detect_pattern_signals,
)


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CandlestickChartPatternBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CandlestickChartPatternBracketFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_bullish_engulfing_detected(self) -> None:
        bars = [
            OhlcBar(open=102.0, high=103.0, low=101.0, close=101.5),
            OhlcBar(open=101.0, high=104.0, low=100.5, close=103.5),
        ]
        long_sig, short_sig = detect_pattern_signals(bars)
        self.assertTrue(long_sig)
        self.assertFalse(short_sig)

    def test_bracket_pct_positive(self) -> None:
        stop_pct, take_pct = bracket_pcts_from_bar(
            OhlcBar(open=100.0, high=105.0, low=98.0, close=104.0),
        )
        self.assertGreater(stop_pct, 0.0)
        self.assertGreater(take_pct, 0.0)

    def test_strategy_warmup_path(self) -> None:
        config = CandlestickChartPatternBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CandlestickChartPatternBracketFlip(config)
        close = 50000.0
        for index in range(8):
            close += 100.0
            strategy.on_historical_data(_bar(close - 50, close + 100, close - 100, close, index + 1))
        self.assertEqual(len(strategy._bars), 3)


if __name__ == "__main__":
    unittest.main()
