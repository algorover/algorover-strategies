from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dynamic_dual_ema_trailing_stop as strategy_package
from strategies.dynamic_dual_ema_trailing_stop.strategy import DynamicDualEmaTrailingStopConfig
from strategies.dynamic_dual_ema_trailing_stop.strategy import _WilderAtr
from strategies.dynamic_dual_ema_trailing_stop.strategy import fmz_action


class SignalRulesTest(unittest.TestCase):
    def test_bullish_state_enters_or_reverses_long(self) -> None:
        inputs = {
            "close": 110.0,
            "fast_ema": 105.0,
            "slow_ema": 100.0,
            "macd": 2.0,
            "signal": 1.0,
            "atr": 3.0,
            "stop_multiplier": 4.0,
            "profit_target_multiplier": 2.0,
        }
        self.assertEqual(fmz_action(**inputs, position="FLAT"), "ENTER_LONG")
        self.assertEqual(fmz_action(**inputs, position="SHORT"), "ENTER_LONG")
        self.assertIsNone(fmz_action(**inputs, position="LONG"))

    def test_bearish_state_enters_or_reverses_short(self) -> None:
        inputs = {
            "close": 90.0,
            "fast_ema": 95.0,
            "slow_ema": 100.0,
            "macd": -2.0,
            "signal": -1.0,
            "atr": 3.0,
            "stop_multiplier": 4.0,
            "profit_target_multiplier": 2.0,
        }
        self.assertEqual(fmz_action(**inputs, position="FLAT"), "ENTER_SHORT")
        self.assertEqual(fmz_action(**inputs, position="LONG"), "ENTER_SHORT")
        self.assertIsNone(fmz_action(**inputs, position="SHORT"))

    def test_same_close_levels_do_not_exit_with_positive_atr(self) -> None:
        common = {
            "close": 100.0,
            "fast_ema": 100.0,
            "slow_ema": 100.0,
            "macd": 0.0,
            "signal": 0.0,
            "atr": 2.0,
            "stop_multiplier": 4.0,
            "profit_target_multiplier": 2.0,
        }
        self.assertIsNone(fmz_action(**common, position="LONG"))
        self.assertIsNone(fmz_action(**common, position="SHORT"))

    def test_zero_atr_hits_the_inclusive_profit_targets(self) -> None:
        common = {
            "close": 100.0,
            "fast_ema": 100.0,
            "slow_ema": 100.0,
            "macd": 0.0,
            "signal": 0.0,
            "atr": 0.0,
            "stop_multiplier": 4.0,
            "profit_target_multiplier": 2.0,
        }
        self.assertEqual(fmz_action(**common, position="LONG"), "EXIT_LONG")
        self.assertEqual(fmz_action(**common, position="SHORT"), "EXIT_SHORT")

    def test_wilder_atr_uses_sma_seed_then_recursive_smoothing(self) -> None:
        atr = _WilderAtr(3)
        atr.update_raw(11.0, 9.0, 10.0)
        atr.update_raw(13.0, 10.0, 12.0)
        self.assertFalse(atr.initialized)
        atr.update_raw(14.0, 11.0, 13.0)
        self.assertTrue(atr.initialized)
        self.assertAlmostEqual(atr.value, 8.0 / 3.0)
        atr.update_raw(17.0, 12.0, 16.0)
        self.assertAlmostEqual(atr.value, 31.0 / 9.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicDualEmaTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_period=60,
            slow_ema_period=90,
            atr_period=24,
            stop_multiplier=4.0,
            profit_target_multiplier=2.0,
            order_quantity=1.0,
            warmup_days=120,
        )
        self.assertEqual(
            (
                config.fast_ema_period,
                config.slow_ema_period,
                config.atr_period,
                config.stop_multiplier,
                config.profit_target_multiplier,
            ),
            (60, 90, 24, 4.0, 2.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicDualEmaTrailingStopConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dynamic_dual_ema_trailing_stop", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicDualEmaTrailingStop")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicDualEmaTrailingStopConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicDualEmaTrailingStop", "DynamicDualEmaTrailingStopConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-dual-ema-trailing-stop")


if __name__ == "__main__":
    unittest.main()
