from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_bottom_reversal_early_warning as strategy_package
from strategies.macd_bottom_reversal_early_warning.strategy import (
    MacdBottomReversalEarlyWarningConfig,
)
from strategies.macd_bottom_reversal_early_warning.strategy import reversal_signal


class SignalRulesTest(unittest.TestCase):
    def test_bottom_zone_uses_previous_golden_cross(self) -> None:
        action = reversal_signal(0.0, 0.1, 0.2, 0.1, 90.0, 100.0, 0.1, 120.0, 0.4)
        self.assertEqual(action, "ENTER_LONG")

    def test_top_zone_uses_previous_death_cross(self) -> None:
        action = reversal_signal(0.2, 0.1, 0.0, 0.1, 110.0, 80.0, -0.2, 100.0, 0.1)
        self.assertEqual(action, "ENTER_SHORT")

    def test_first_cross_and_non_divergent_cross_do_not_signal(self) -> None:
        self.assertIsNone(reversal_signal(0.0, 0.1, 0.2, 0.1, 90.0, None, None, None, None))
        self.assertIsNone(reversal_signal(0.0, 0.1, 0.2, 0.1, 110.0, 100.0, 0.1, None, None))
        self.assertIsNone(reversal_signal(0.2, 0.1, 0.0, 0.1, 90.0, None, None, 100.0, 0.1))

    def test_non_crossing_bar_does_not_signal(self) -> None:
        action = reversal_signal(0.2, 0.1, 0.3, 0.1, 90.0, 100.0, 0.1, 80.0, 0.5)
        self.assertIsNone(action)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdBottomReversalEarlyWarningConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            warmup_days=209,
        )
        self.assertEqual((config.fast_length, config.slow_length, config.signal_length), (12, 26, 9))
        self.assertEqual(config.stop_loss_pct, 10.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdBottomReversalEarlyWarningConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, 5000)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_bottom_reversal_early_warning",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdBottomReversalEarlyWarning")
        self.assertEqual(descriptor.config_cls.__name__, "MacdBottomReversalEarlyWarningConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdBottomReversalEarlyWarning", "MacdBottomReversalEarlyWarningConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-bottom-reversal-early-warning")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
