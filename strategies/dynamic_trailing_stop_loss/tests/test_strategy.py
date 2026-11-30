from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dynamic_trailing_stop_loss as strategy_package
from strategies.dynamic_trailing_stop_loss.strategy import DynamicTrailingStopLossConfig
from strategies.dynamic_trailing_stop_loss.strategy import TrailingStopState
from strategies.dynamic_trailing_stop_loss.strategy import entry_signal


class SignalRulesTest(unittest.TestCase):
    def test_entry_requires_fast_cross_and_close_above_trend(self) -> None:
        self.assertTrue(entry_signal(99.0, 100.0, 101.0, 100.0, 105.0, 104.0))
        self.assertFalse(entry_signal(99.0, 100.0, 101.0, 100.0, 104.0, 104.0))
        self.assertFalse(entry_signal(101.0, 100.0, 102.0, 100.0, 105.0, 104.0))

    def test_fixed_lower_stop_exits_only_after_close_crosses_below(self) -> None:
        state = TrailingStopState(0.035, 0.0065, 0.003)
        self.assertEqual(state.update(100.0, True), "ENTER_LONG")
        self.assertIsNone(state.update(96.5, False))
        self.assertEqual(state.update(96.4, False), "EXIT_LONG")

    def test_trailing_stop_arms_ratchets_and_exits(self) -> None:
        state = TrailingStopState(0.035, 0.0065, 0.003)
        self.assertEqual(state.update(100.0, True), "ENTER_LONG")
        self.assertIsNone(state.update(100.7, False))
        self.assertTrue(state.trail_active)
        self.assertAlmostEqual(state.trail_stop or 0.0, 100.7 * 0.997)
        self.assertIsNone(state.update(102.0, False))
        self.assertAlmostEqual(state.trail_stop or 0.0, 102.0 * 0.997)
        self.assertEqual(state.update(101.6, False), "EXIT_LONG")

    def test_redundant_buy_is_suppressed_until_an_exit(self) -> None:
        state = TrailingStopState(0.035, 0.0065, 0.003)
        self.assertEqual(state.update(100.0, True), "ENTER_LONG")
        self.assertIsNone(state.update(101.0, True))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicTrailingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stop_loss_pct=0.035,
            trail_arm_pct=0.0065,
            trail_stop_pct=0.003,
            fast_ema_length=14,
            slow_ema_length=22,
            trend_ema_length=200,
            order_quantity=1.0,
            warmup_days=9,
        )
        self.assertEqual(
            (
                config.stop_loss_pct,
                config.trail_arm_pct,
                config.trail_stop_pct,
                config.fast_ema_length,
                config.slow_ema_length,
                config.trend_ema_length,
            ),
            (0.035, 0.0065, 0.003, 14, 22, 200),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicTrailingStopLossConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.trend_ema_length)
        self.assertTrue(0.0 <= config.trail_stop_pct < 1.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dynamic_trailing_stop_loss", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicTrailingStopLoss")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicTrailingStopLossConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicTrailingStopLoss", "DynamicTrailingStopLossConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-trailing-stop-loss")


if __name__ == "__main__":
    unittest.main()
