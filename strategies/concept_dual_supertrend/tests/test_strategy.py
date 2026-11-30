from __future__ import annotations

import json
import unittest
from pathlib import Path

from strategies.concept_dual_supertrend.strategy import PineAtrState
from strategies.concept_dual_supertrend.strategy import PineSupertrendState


class ConceptDualSupertrendRulesTest(unittest.TestCase):
    def test_package_metadata_preserves_source_defaults_and_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text())
        self.assertEqual(
            {
                "fast_multiplier": config["strategy"]["fast_multiplier"],
                "slow_multiplier": config["strategy"]["slow_multiplier"],
                "fast_period": config["strategy"]["fast_period"],
                "slow_period": config["strategy"]["slow_period"],
            },
            {
                "fast_multiplier": 2.0,
                "slow_multiplier": 3.0,
                "fast_period": 10,
                "slow_period": 10,
            },
        )

    def test_rma_atr_waits_for_seed_then_uses_wilder_smoothing(self) -> None:
        indicator = PineAtrState(period=3, use_rma=True)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertIsNone(indicator.update(13.0, 10.0, 12.0))
        self.assertEqual(indicator.update(14.0, 11.0, 13.0), 8.0 / 3.0)
        self.assertAlmostEqual(indicator.update(18.0, 13.0, 17.0), 31.0 / 9.0)

    def test_sma_true_range_mode_uses_only_the_rolling_window(self) -> None:
        indicator = PineAtrState(period=2, use_rma=False)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertEqual(indicator.update(14.0, 10.0, 13.0), 3.0)
        self.assertEqual(indicator.update(15.0, 14.0, 14.0), 3.0)

    def test_slow_state_emits_source_direction_on_trend_flips(self) -> None:
        indicator = PineSupertrendState(period=1, multiplier=1.0)
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), (1, False, False))
        self.assertEqual(indicator.update(8.0, 6.0, 7.0), (-1, False, True))
        self.assertEqual(indicator.update(13.0, 11.0, 12.0), (1, True, False))

    def test_reset_restores_initial_trend_and_warmup(self) -> None:
        indicator = PineSupertrendState(period=2, multiplier=2.0)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(12.0, 10.0, 11.0)
        indicator.reset()
        self.assertEqual(indicator.trend, 1)
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), (1, False, False))

    def test_invalid_numeric_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ATR period"):
            PineAtrState(period=0, use_rma=True)
        with self.assertRaisesRegex(ValueError, "ATR multiplier"):
            PineSupertrendState(period=10, multiplier=0.0)


if __name__ == "__main__":
    unittest.main()
