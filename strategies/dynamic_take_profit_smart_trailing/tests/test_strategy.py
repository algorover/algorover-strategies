from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_take_profit_smart_trailing.strategy import DynamicTakeProfitSmartTrailing
from strategies.dynamic_take_profit_smart_trailing.strategy import DynamicTakeProfitSmartTrailingConfig
from strategies.dynamic_take_profit_smart_trailing.strategy import LongExitState
from strategies.dynamic_take_profit_smart_trailing.strategy import has_price_drop_signal


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_config(**overrides) -> DynamicTakeProfitSmartTrailingConfig:
    """Build an explicit source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "percent_drop": -0.98,
        "target_profit_percent": 1.23,
        "trailing_stop_percent": 0.6,
        "order_fraction": 1.0,
        "warmup_days": 0,
    }
    values.update(overrides)
    return DynamicTakeProfitSmartTrailingConfig(**values)


class SourceBehaviorTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = DynamicTakeProfitSmartTrailing(make_config())
        self.assertEqual(strategy.config.percent_drop, -0.98)
        self.assertEqual(strategy.config.target_profit_percent, 1.23)
        self.assertEqual(strategy.config.trailing_stop_percent, 0.6)

    def test_price_drop_signal_uses_open_and_low_with_inclusive_threshold(self) -> None:
        self.assertTrue(has_price_drop_signal(100.0, 99.02, -0.98))
        self.assertFalse(has_price_drop_signal(100.0, 99.03, -0.98))

    def test_exit_state_preserves_fixed_target_and_entry_based_trailing_offset(self) -> None:
        state = LongExitState(target_profit_percent=1.23, trailing_stop_percent=0.6)
        state.activate(100.0)
        decision = state.update(high_price=100.8, low_price=100.3)
        self.assertFalse(decision.should_exit)
        self.assertAlmostEqual(decision.target_price, 101.23)
        self.assertAlmostEqual(decision.trailing_stop_price, 100.2)
        decision = state.update(high_price=101.0, low_price=100.39)
        self.assertTrue(decision.should_exit)
        self.assertEqual(decision.reason, "trailing_stop")
        self.assertAlmostEqual(decision.trailing_stop_price, 100.4)

    def test_profit_target_has_priority_when_both_levels_are_touched(self) -> None:
        state = LongExitState(target_profit_percent=1.23, trailing_stop_percent=0.6)
        state.activate(100.0)
        decision = state.update(high_price=101.23, low_price=99.0)
        self.assertTrue(decision.should_exit)
        self.assertEqual(decision.reason, "target_profit")


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DynamicTakeProfitSmartTrailingConfig(**strategy_values)
        DynamicTakeProfitSmartTrailing(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days, 0)

    def test_local_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy("dynamic_take_profit_smart_trailing")
        self.assertIs(descriptor.config_cls, DynamicTakeProfitSmartTrailingConfig)
        self.assertIs(descriptor.strategy_cls, DynamicTakeProfitSmartTrailing)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DynamicTakeProfitSmartTrailing(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            DynamicTakeProfitSmartTrailing(make_config(percent_drop=-100.01))
        with self.assertRaises(ValueError):
            DynamicTakeProfitSmartTrailing(make_config(warmup_days=-1))


if __name__ == "__main__":
    unittest.main()
