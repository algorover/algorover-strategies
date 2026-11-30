import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_trend_range_breakout_atr_bracket import (
    AdaptiveTrendRangeBreakoutAtrBracket,
    AdaptiveTrendRangeBreakoutAtrBracketConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 200:.1f}"),
        high=Price.from_str(f"{close + 400:.1f}"),
        low=Price.from_str(f"{close - 400:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("210.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AdaptiveTrendRangeBreakoutAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.assertEqual(config.risk_reward, 3.0)

    def test_indicator_path_warms(self) -> None:
        config = AdaptiveTrendRangeBreakoutAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            ema_length=5,
            rsi_length=5,
            obv_length=5,
            atr_length=5,
            adx_length=5,
        )
        strategy = AdaptiveTrendRangeBreakoutAtrBracket(config)
        for i in range(30):
            close = 50000.0 + math.sin(i / 2.5) * 1200.0
            result = strategy._advance(_bar(close, i + 1), trade=False)
            if i >= 25:
                self.assertIsNotNone(result)

    def test_breakout_obv_uses_obv_length_lag(self) -> None:
        config = AdaptiveTrendRangeBreakoutAtrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            ema_length=3,
            rsi_length=3,
            obv_length=3,
            atr_length=3,
            adx_length=3,
            use_trend_trading=False,
            use_range_trading=False,
            use_breakout_trading=True,
        )
        strategy = AdaptiveTrendRangeBreakoutAtrBracket(config)
        closes = [100.0, 101.0, 102.0, 103.0, 104.0, 130.0]
        for i, close in enumerate(closes):
            strategy._advance(_bar(close, i + 1), trade=False)
        self.assertGreater(strategy._obv_lagged_cum, 0.0)


if __name__ == "__main__":
    unittest.main()
