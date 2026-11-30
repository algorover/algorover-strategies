import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.htf_candle_range_breakout_bracket_flip import (
    HtfCandleRangeBreakoutBracketFlip,
    HtfCandleRangeBreakoutBracketFlipConfig,
)


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, index: int) -> Bar:
    ts = index * 14_400_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HtfCandleRangeBreakoutBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
        )
        strategy = HtfCandleRangeBreakoutBracketFlip(config)
        self.assertEqual(strategy.config.stop_loss_multiplier, 1.5)

    def test_advance_synthetic_bars(self) -> None:
        chart_type = BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL")
        htf_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        config = HtfCandleRangeBreakoutBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=chart_type,
            warmup_days=30,
        )
        strategy = HtfCandleRangeBreakoutBracketFlip(config)
        bar_count = min(3000, config.warmup_days * 6)
        price = 50000.0
        for index in range(bar_count):
            price += 80.0 if index % 2 == 0 else -60.0
            o = price - 30.0
            c = price + 30.0
            h = max(o, c) + 150.0
            l = min(o, c) - 150.0
            strategy._advance_htf(_bar(htf_type, o, h, l, c, index))
            long_sig, short_sig = strategy._advance_signal(
                _bar(chart_type, o, h, l, c, index),
                trade=False,
            )
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
