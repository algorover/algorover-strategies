from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.multiple_indicator_quantitative_trading.strategy import MultipleIndicatorQuantitativeTradingConfig
from strategies.multiple_indicator_quantitative_trading.strategy import composite_conditions
from strategies.multiple_indicator_quantitative_trading.strategy import edge_signals
from strategies.multiple_indicator_quantitative_trading.strategy import fixed_exit_hits


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_representable_fmz_defaults(self) -> None:
        config = MultipleIndicatorQuantitativeTradingConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(config.ema_fast_length, 10)
        self.assertEqual(config.ema_slow_length, 20)
        self.assertEqual(config.vwma_length, 20)
        self.assertEqual(config.supertrend_period, 22)
        self.assertEqual(config.supertrend_multiplier, 5.0)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual((config.oversold, config.overbought), (44.0, 56.0))
        self.assertEqual((config.macd_long_ema_length, config.macd_signal_ema_length), (26, 9))
        self.assertEqual((config.adx_smoothing, config.di_length, config.adx_threshold), (14, 14, 25.0))
        self.assertEqual(config.volume_ema_length, 10)
        self.assertTrue(config.multiple_signals)
        self.assertEqual((config.stop_loss_percent, config.take_profit_percent), (0.5, 1.5))
        self.assertEqual(config.reverse_limit, 1024)
        self.assertTrue(config.averaging_position)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        config = MultipleIndicatorQuantitativeTradingConfig(**document["strategy"])
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.take_profit_percent, config.stop_loss_percent)
        self.assertGreaterEqual(config.warmup_days * 24, config.macd_long_ema_length)


class SignalSemanticsTest(unittest.TestCase):
    def test_composite_conditions_preserve_direction_and_strict_thresholds(self) -> None:
        common = {
            "close": 110.0,
            "vwap": 105.0,
            "vwma": 104.0,
            "ema_fast": 108.0,
            "ema_slow": 106.0,
            "rsi": 57.0,
            "oversold": 44.0,
            "overbought": 56.0,
            "macd_signal_ema": 107.0,
            "macd_long_ema": 105.0,
            "adx": 26.0,
            "adx_threshold": 25.0,
            "volume": 101.0,
            "volume_ema": 100.0,
            "trend": 1,
        }
        self.assertEqual(composite_conditions(**common), (True, False))
        self.assertEqual(composite_conditions(**(common | {"rsi": 56.0})), (False, False))
        short = common | {
            "close": 90.0,
            "vwap": 95.0,
            "vwma": 96.0,
            "ema_fast": 92.0,
            "ema_slow": 94.0,
            "rsi": 43.0,
            "macd_signal_ema": 91.0,
            "macd_long_ema": 93.0,
            "trend": -1,
        }
        self.assertEqual(composite_conditions(**short), (False, True))

    def test_multiple_signal_mode_emits_each_new_conjunction_edge(self) -> None:
        self.assertEqual(
            edge_signals(
                buy_condition=True,
                sell_condition=False,
                previous_buy_condition=False,
                previous_sell_condition=False,
                multiple_signals=True,
                latched_side=0,
            ),
            (True, False, 1),
        )
        self.assertEqual(
            edge_signals(
                buy_condition=True,
                sell_condition=False,
                previous_buy_condition=True,
                previous_sell_condition=False,
                multiple_signals=True,
                latched_side=1,
            ),
            (False, False, 1),
        )

    def test_fixed_exits_use_strict_long_and_short_boundaries(self) -> None:
        self.assertEqual(
            fixed_exit_hits(
                side=1,
                entry_price=100.0,
                high=101.6,
                low=99.5,
                stop_loss_percent=0.5,
                take_profit_percent=1.5,
            ),
            (False, True),
        )
        self.assertEqual(
            fixed_exit_hits(
                side=-1,
                entry_price=100.0,
                high=100.49,
                low=98.51,
                stop_loss_percent=0.5,
                take_profit_percent=1.5,
            ),
            (False, False),
        )


class DiscoveryTest(unittest.TestCase):
    def test_package_exports_and_discovers_exactly_one_pair(self) -> None:
        package = __import__("strategies.multiple_indicator_quantitative_trading", fromlist=["__all__"])
        self.assertEqual(len(package.__all__), 2)
        descriptor = resolve_strategy(
            "multiple_indicator_quantitative_trading",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MultipleIndicatorQuantitativeTradingConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "MultipleIndicatorQuantitativeTradingStrategy")


if __name__ == "__main__":
    unittest.main()
