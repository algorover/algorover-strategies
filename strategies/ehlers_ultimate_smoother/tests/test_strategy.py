"""Public contracts for Ehlers Ultimate Smoother."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from strategies.ehlers_ultimate_smoother.strategy import (
    smoother_direction,
    ultimate_smoother_coefficients,
)


class UltimateSmootherTests(unittest.TestCase):
    def test_slope_turn_requires_matching_ema_regime(self) -> None:
        cases = (
            ((-0.2, 0.1, 101.0, 100.0), "LONG"),
            ((0.2, -0.1, 99.0, 100.0), "SHORT"),
            ((-0.2, 0.1, 99.0, 100.0), None),
            ((0.2, -0.1, 101.0, 100.0), None),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(smoother_direction(*arguments), expected)

    def test_indicator_period_must_be_at_least_four(self) -> None:
        for period in (0, 1, 2, 3):
            with self.subTest(period=period), self.assertRaisesRegex(ValueError, "at least 4"):
                ultimate_smoother_coefficients(period)
        coefficients = ultimate_smoother_coefficients(4)
        self.assertEqual(len(coefficients), 3)

    def test_default_preset_locks_native_optimization_contract(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        strategy = preset["strategy"]
        self.assertEqual(strategy["instrument_id"], "ETHUSDT-PERP.BINANCE")
        self.assertEqual(strategy["bar_type"], "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.assertEqual(strategy["ema_period"], 200)
        self.assertEqual(strategy["atr_period"], 14)
        self.assertEqual(strategy["order_fraction"], 0.8)
        backtest = preset["backtest"]
        self.assertEqual(backtest["markets"][0]["data_type"], "bars")
        venue = backtest["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["default_leverage"], 1.0)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_manifest_v2_binds_one_complete_optimized_benchmark(self) -> None:
        root = Path(__file__).parents[1]
        manifest = json.loads((root / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["slug"], "ehlers-ultimate-smoother-trend")
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})
        self.assertEqual(manifest["benchmark"]["preset"], "default")

if __name__ == "__main__":
    unittest.main()
