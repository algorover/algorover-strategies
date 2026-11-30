from __future__ import annotations

import json
import unittest
from pathlib import Path

from strategies.cross_momentum_sma_rsi.strategy import CrossMomentumSmaRsiConfig
from strategies.cross_momentum_sma_rsi.strategy import entry_signal
from strategies.cross_momentum_sma_rsi.strategy import exit_signal


class SourceSignalTest(unittest.TestCase):
    def test_entry_requires_strict_crossover_and_upper_rsi(self) -> None:
        defaults = {
            "previous_close": 99.0,
            "previous_sma": 100.0,
            "close": 101.0,
            "sma": 100.0,
            "rsi": 61.0,
            "rsi_upper": 60.0,
        }
        self.assertTrue(entry_signal(**defaults))
        self.assertFalse(entry_signal(**(defaults | {"close": 100.0})))
        self.assertFalse(entry_signal(**(defaults | {"previous_close": 101.0})))
        self.assertFalse(entry_signal(**(defaults | {"rsi": 60.0})))

    def test_exit_requires_strict_crossunder_and_lower_rsi(self) -> None:
        defaults = {
            "previous_close": 101.0,
            "previous_sma": 100.0,
            "close": 99.0,
            "sma": 100.0,
            "rsi": 39.0,
            "rsi_lower": 40.0,
        }
        self.assertTrue(exit_signal(**defaults))
        self.assertFalse(exit_signal(**(defaults | {"close": 100.0})))
        self.assertFalse(exit_signal(**(defaults | {"previous_close": 99.0})))
        self.assertFalse(exit_signal(**(defaults | {"rsi": 40.0})))

    def test_explicit_config_accepts_source_defaults(self) -> None:
        config = CrossMomentumSmaRsiConfig(
            instrument_id="SOLUSDT-PERP.BINANCE",
            bar_type="SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            sma_period=20,
            rsi_period=8,
            rsi_upper=60.0,
            rsi_lower=40.0,
            order_fraction=0.1,
            warmup_days=1,
            trade_start_ns=1,
        )
        self.assertEqual(config.sma_period, 20)
        self.assertEqual(config.rsi_period, 8)
        self.assertEqual(config.rsi_upper, 60.0)
        self.assertEqual(config.rsi_lower, 40.0)


class RecommendedPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = CrossMomentumSmaRsiConfig(**strategy)
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(market["venue"], "BINANCE")
        self.assertLess(config.rsi_lower, config.rsi_upper)
        self.assertGreaterEqual(config.warmup_days * 24, config.sma_period)
        self.assertFalse(preset["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
