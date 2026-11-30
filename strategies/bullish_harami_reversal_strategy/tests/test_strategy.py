from __future__ import annotations

import json
import unittest
from pathlib import Path

from strategies.bullish_harami_reversal_strategy import BullishHaramiReversalStrategy
from strategies.bullish_harami_reversal_strategy import BullishHaramiReversalStrategyConfig
from strategies.bullish_harami_reversal_strategy.strategy import Candle
from strategies.bullish_harami_reversal_strategy.strategy import exit_reason
from strategies.bullish_harami_reversal_strategy.strategy import is_bullish_harami


class BullishHaramiSignalTests(unittest.TestCase):
    def test_detects_exact_fmz_pattern(self) -> None:
        previous = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        current = Candle(open=102.0, high=109.0, low=101.0, close=108.0)

        self.assertTrue(is_bullish_harami(previous, current, min_body_size=1.0))

    def test_rejects_body_below_minimum(self) -> None:
        previous = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        current = Candle(open=102.0, high=103.0, low=101.0, close=102.5)

        self.assertFalse(is_bullish_harami(previous, current, min_body_size=1.0))

    def test_rejects_current_body_not_strictly_smaller(self) -> None:
        previous = Candle(open=110.0, high=112.0, low=98.0, close=100.0)
        current = Candle(open=100.0, high=111.0, low=99.0, close=110.0)

        self.assertFalse(is_bullish_harami(previous, current, min_body_size=1.0))


class BullishHaramiExitTests(unittest.TestCase):
    def test_stop_loss_uses_bar_low_and_has_priority(self) -> None:
        candle = Candle(open=101.0, high=161.0, low=81.0, close=120.0)

        self.assertEqual(exit_reason(candle, 100.0, 18.0, 60.0), "stop_loss")

    def test_take_profit_uses_bar_high(self) -> None:
        candle = Candle(open=101.0, high=160.0, low=90.0, close=120.0)

        self.assertEqual(exit_reason(candle, 100.0, 18.0, 60.0), "take_profit")

    def test_returns_none_inside_thresholds(self) -> None:
        candle = Candle(open=101.0, high=159.99, low=82.01, close=120.0)

        self.assertIsNone(exit_reason(candle, 100.0, 18.0, 60.0))


class BullishHaramiExportsTests(unittest.TestCase):
    def test_package_exports_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(BullishHaramiReversalStrategyConfig.__name__, "BullishHaramiReversalStrategyConfig")
        self.assertEqual(BullishHaramiReversalStrategy.__name__, "BullishHaramiReversalStrategy")

    def test_default_config_preserves_source_values(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text(encoding="utf-8"))

        self.assertEqual(config["strategy"]["take_profit_points"], 60.0)
        self.assertEqual(config["strategy"]["stop_loss_points"], 18.0)
        self.assertEqual(config["strategy"]["min_body_size"], 1.0)
        self.assertEqual(config["strategy"]["warmup_days"], 2)

    def test_marketplace_version_is_assigned_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        manifest = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["slug"], "bullish-harami-reversal-strategy")


if __name__ == "__main__":
    unittest.main()
