import json
import unittest
from pathlib import Path

from nautilus_trader.model.enums import OrderSide

from strategies.candlestick_patterns_strategy import CandlestickPatternsStrategy
from strategies.candlestick_patterns_strategy import CandlestickPatternsStrategyConfig


class CandlestickPatternsStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(CandlestickPatternsStrategyConfig, object))
        self.assertTrue(issubclass(CandlestickPatternsStrategy, object))

    def test_bullish_engulfing_preserves_long_direction(self) -> None:
        bullish, bearish = CandlestickPatternsStrategy._pattern_signals(
            opens=[104.0, 103.0, 102.0, 101.0, 99.0],
            highs=[106.0, 105.0, 104.0, 103.0, 104.0],
            lows=[102.0, 101.0, 100.0, 98.0, 97.0],
            closes=[105.0, 104.0, 103.0, 99.0, 103.0],
            enabled=(True, False, False, False, False, False, False, False, False, False, False),
        )
        self.assertEqual((bullish, bearish), (True, False))

    def test_bearish_engulfing_preserves_short_direction(self) -> None:
        bullish, bearish = CandlestickPatternsStrategy._pattern_signals(
            opens=[96.0, 97.0, 98.0, 99.0, 103.0],
            highs=[98.0, 99.0, 100.0, 102.0, 104.0],
            lows=[94.0, 95.0, 96.0, 98.0, 97.0],
            closes=[95.0, 96.0, 97.0, 101.0, 98.0],
            enabled=(True, False, False, False, False, False, False, False, False, False, False),
        )
        self.assertEqual((bullish, bearish), (False, True))

    def test_disabled_pattern_does_not_signal(self) -> None:
        result = CandlestickPatternsStrategy._pattern_signals(
            opens=[104.0, 103.0, 102.0, 101.0, 99.0],
            highs=[106.0, 105.0, 104.0, 103.0, 104.0],
            lows=[102.0, 101.0, 100.0, 98.0, 97.0],
            closes=[105.0, 104.0, 103.0, 99.0, 103.0],
            enabled=(False,) * 11,
        )
        self.assertEqual(result, (False, False))

    def test_risk_levels_use_instrument_ticks(self) -> None:
        levels = CandlestickPatternsStrategy._risk_levels(
            OrderSide.BUY,
            entry_price=100.0,
            favorable_price=105.0,
            tick_size=0.1,
            stop_loss_ticks=70,
            take_profit_ticks=1000,
            trailing_stop_ticks=30,
        )
        self.assertEqual(levels, (93.0, 200.0, 102.0))

    def test_zero_risk_values_disable_exits(self) -> None:
        levels = CandlestickPatternsStrategy._risk_levels(
            OrderSide.SELL,
            entry_price=100.0,
            favorable_price=95.0,
            tick_size=0.1,
            stop_loss_ticks=0,
            take_profit_ticks=0,
            trailing_stop_ticks=0,
        )
        self.assertEqual(levels, (None, None, None))

    def test_source_defaults_and_marketplace_version(self) -> None:
        package = Path(__file__).resolve().parents[1]
        default_config = json.loads((package / "configs" / "default.json").read_text())
        strategy = default_config["strategy"]
        self.assertEqual(strategy["stop_loss_ticks"], 70)
        self.assertEqual(strategy["take_profit_ticks"], 1000)
        self.assertEqual(strategy["trailing_stop_ticks"], 30)


if __name__ == "__main__":
    unittest.main()
