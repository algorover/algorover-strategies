import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AggregationSource, BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema20_50_rr_pct_bracket_flip import Ema2050RrPctBracketFlip, Ema2050RrPctBracketFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class Ema2050RrPctBracketFlipTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema2050RrPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = Ema2050RrPctBracketFlip(config)
        self.assertEqual(strategy.config.reward_risk_ratio, 2.0)

    def test_advance_emits_cross_without_exception(self) -> None:
        config = Ema2050RrPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=2,
            slow_length=3,
        )
        strategy = Ema2050RrPctBracketFlip(config)
        for idx, close in enumerate((100.0, 90.0, 80.0, 70.0, 120.0)):
            long_sig, short_sig = strategy._advance(close, trade=idx == 4)
            if idx < 4:
                self.assertFalse(long_sig)
                self.assertFalse(short_sig)
        self.assertTrue(long_sig)
        self.assertFalse(short_sig)


if __name__ == "__main__":
    unittest.main()
