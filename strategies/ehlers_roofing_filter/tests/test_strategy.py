"""Public contracts for the Ehlers Roofing Filter strategy."""

from __future__ import annotations

import math
import json
from pathlib import Path
import unittest

from strategies.ehlers_roofing_filter.strategy import (
    EhlersRoofingFilter,
    EhlersRoofingFilterConfig,
    RoofingFilterState,
    next_stop,
    roofing_direction,
    validate_parameters,
)


class RoofingFilterTests(unittest.TestCase):
    def test_filter_matches_reference_recurrence_without_future_values(self) -> None:
        state = RoofingFilterState(48, 10)
        first = state.update(100.0)
        second = state.update(101.0)
        third = state.update(99.0)

        hp_angle = math.sqrt(2.0) * math.pi / 48
        alpha = (
            math.cos(hp_angle) + math.sin(hp_angle) - 1.0
        ) / math.cos(hp_angle)
        expected_hp = (1.0 - alpha / 2.0) ** 2 * (99.0 - 2.0 * 101.0 + 100.0)
        lp_angle = math.sqrt(2.0) * math.pi / 10
        a1 = math.exp(-lp_angle)
        c2 = 2.0 * a1 * math.cos(lp_angle)
        c3 = -(a1 * a1)
        c1 = 1.0 - c2 - c3

        self.assertEqual((first, second), (0.0, 0.0))
        self.assertAlmostEqual(third, c1 * expected_hp / 2.0, places=12)
        self.assertTrue(math.isfinite(third))

    def test_filter_periods_require_high_pass_above_low_pass(self) -> None:
        for hp_period, lp_period in ((3, 2), (10, 3), (10, 10), (8, 12)):
            with self.subTest(periods=(hp_period, lp_period)), self.assertRaisesRegex(
                ValueError,
                "hp_period > lp_period >= 4",
            ):
                RoofingFilterState(hp_period, lp_period)

    def test_zero_cross_requires_matching_ema_regime(self) -> None:
        cases = (
            ((-0.1, 0.2, 101.0, 100.0), "LONG"),
            ((0.1, -0.2, 99.0, 100.0), "SHORT"),
            ((-0.1, 0.2, 99.0, 100.0), None),
            ((0.1, -0.2, 101.0, 100.0), None),
            ((0.1, 0.2, 101.0, 100.0), None),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(roofing_direction(*arguments), expected)

    def test_trailing_stop_only_moves_in_the_favorable_direction(self) -> None:
        self.assertEqual(next_stop("LONG", 95.0, 110.0, 2.0, 2.0), 106.0)
        self.assertEqual(next_stop("LONG", 106.0, 108.0, 2.0, 2.0), 106.0)
        self.assertEqual(next_stop("SHORT", 105.0, 90.0, 2.0, 2.0), 94.0)
        self.assertEqual(next_stop("SHORT", 94.0, 92.0, 2.0, 2.0), 94.0)

    def test_parameters_reject_excess_notional_and_invalid_periods(self) -> None:
        with self.assertRaisesRegex(ValueError, "<= 1"):
            validate_parameters(48, 10, 1.01)
        with self.assertRaisesRegex(ValueError, "hp_period > lp_period"):
            validate_parameters(10, 10, 0.8)
        validate_parameters(48, 10, 0.8)

    def test_strategy_exports_native_config_and_adapter(self) -> None:
        self.assertEqual(EhlersRoofingFilterConfig.__name__, "EhlersRoofingFilterConfig")
        self.assertEqual(EhlersRoofingFilter.__name__, "EhlersRoofingFilter")

    def test_default_preset_locks_native_backtest_contract(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        strategy = preset["strategy"]
        self.assertEqual(strategy["instrument_id"], "ETHUSDT-PERP.BINANCE")
        self.assertEqual(strategy["bar_type"], "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.assertEqual(strategy["atr_period"], 14)
        self.assertEqual(strategy["hp_period"], 36)
        self.assertEqual(strategy["lp_period"], 16)
        self.assertEqual(strategy["ema_period"], 300)
        self.assertEqual(strategy["atr_stop_multiple"], 2.5)
        self.assertEqual(strategy["max_hold_bars"], 96)
        self.assertEqual(strategy["order_fraction"], 0.5)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["default_leverage"], 1.0)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_marketplace_v2_binds_one_real_default_benchmark(self) -> None:
        root = Path(__file__).parents[1]
        manifest = json.loads((root / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["slug"], "ehlers-roofing-filter-trend")
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})
        benchmark = manifest["benchmark"]
        self.assertEqual(benchmark["preset"], "default")

if __name__ == "__main__":
    unittest.main()
