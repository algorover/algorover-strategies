"""Public contracts for the Ehlers Instantaneous Trendline strategy."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from strategies.ehlers_instantaneous_trendline.strategy import (
    EhlersInstantaneousTrendline,
    EhlersInstantaneousTrendlineConfig,
    InstantaneousTrendState,
    itrend_direction,
    position_actions,
    validate_parameters,
)


class InstantaneousTrendlineTests(unittest.TestCase):
    def test_bootstrap_uses_weighted_three_bar_price(self) -> None:
        state = InstantaneousTrendState(alpha=2.0 / 21.0)
        state.update(100.0)
        state.update(102.0)
        itrend, _ = state.update(104.0)
        self.assertAlmostEqual(itrend, (104.0 + 2.0 * 102.0 + 100.0) / 4.0)

    def test_trigger_uses_two_bar_itrend_lag(self) -> None:
        state = InstantaneousTrendState(alpha=2.0 / 21.0)
        outputs = [state.update(float(price)) for price in range(100, 110)]
        current = outputs[-1][0]
        lag_two = outputs[-3][0]
        self.assertAlmostEqual(outputs[-1][1], 2.0 * current - lag_two)

    def test_state_rejects_invalid_alpha_and_non_finite_price(self) -> None:
        for alpha in (0.0, 1.0, math.inf):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, "alpha"):
                InstantaneousTrendState(alpha)
        with self.assertRaisesRegex(ValueError, "finite"):
            InstantaneousTrendState(0.1).update(math.nan)

    def test_cross_requires_matching_ema_regime(self) -> None:
        cases = (
            ((99.0, 100.0, 101.0, 100.5, 101.0, 100.0), "LONG"),
            ((101.0, 100.0, 99.0, 99.5, 99.0, 100.0), "SHORT"),
            ((99.0, 100.0, 101.0, 100.5, 99.0, 100.0), None),
            ((101.0, 100.0, 99.0, 99.5, 101.0, 100.0), None),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(itrend_direction(*arguments), expected)

    def test_reverse_signal_closes_and_enters_opposite_side_on_same_bar(self) -> None:
        self.assertEqual(position_actions("SHORT", True, False), (True, "SHORT"))
        self.assertEqual(position_actions("LONG", False, True), (True, "LONG"))
        self.assertEqual(position_actions("LONG", False, False), (False, "LONG"))
        self.assertEqual(position_actions(None, True, False), (False, None))

    def test_parameters_reject_periods_below_four_and_excess_notional(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 4"):
            validate_parameters(3, 200, 0.6)
        with self.assertRaisesRegex(ValueError, "<= 1"):
            validate_parameters(20, 200, 1.01)
        validate_parameters(20, 200, 0.6)

    def test_strategy_exports_native_config_and_adapter(self) -> None:
        self.assertEqual(
            EhlersInstantaneousTrendlineConfig.__name__,
            "EhlersInstantaneousTrendlineConfig",
        )
        self.assertEqual(
            EhlersInstantaneousTrendline.__name__,
            "EhlersInstantaneousTrendline",
        )

    def test_default_preset_locks_native_contract(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(
                encoding="utf-8",
            )
        )
        strategy = preset["strategy"]
        self.assertEqual(strategy["instrument_id"], "ETHUSDT-PERP.BINANCE")
        self.assertEqual(
            strategy["bar_type"],
            "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(strategy["trend_period"], 10)
        self.assertEqual(strategy["ema_period"], 300)
        self.assertEqual(strategy["order_fraction"], 0.6)
        self.assertNotIn("atr_period", strategy)
        self.assertNotIn("atr_stop_multiple", strategy)
        self.assertNotIn("max_hold_bars", strategy)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["default_leverage"], 1.0)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_publish_candidate_has_v2_manifest_and_one_six_file_benchmark(self) -> None:
        strategy_dir = Path(__file__).parents[1]
        manifest = json.loads(
            (strategy_dir / "marketplace.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["benchmark"]["preset"], "default")
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})

if __name__ == "__main__":
    unittest.main()
