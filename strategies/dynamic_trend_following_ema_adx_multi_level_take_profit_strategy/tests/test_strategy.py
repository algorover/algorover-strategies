from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_trend_following_ema_adx_multi_level_take_profit_strategy.strategy import DynamicTrendEmaAdxMultiLevelTakeProfit
from strategies.dynamic_trend_following_ema_adx_multi_level_take_profit_strategy.strategy import DynamicTrendEmaAdxMultiLevelTakeProfitConfig
from strategies.dynamic_trend_following_ema_adx_multi_level_take_profit_strategy.strategy import EmaAdxSignalState
from strategies.dynamic_trend_following_ema_adx_multi_level_take_profit_strategy.strategy import ExitPlan


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_config(**overrides) -> DynamicTrendEmaAdxMultiLevelTakeProfitConfig:
    """Build an explicit source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "ema_length": 50,
        "adx_length": 14,
        "atr_length": 14,
        "adx_threshold": 20.0,
        "risk_reward": 2.0,
        "tp1_ratio": 1.0,
        "tp2_ratio": 2.0,
        "trail_atr": 3.0,
        "notional_fraction": 2.5,
        "warmup_days": 10,
    }
    values.update(overrides)
    return DynamicTrendEmaAdxMultiLevelTakeProfitConfig(**values)


class SourceBehaviorTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = DynamicTrendEmaAdxMultiLevelTakeProfit(make_config())
        self.assertEqual(strategy.config.ema_length, 50)
        self.assertEqual(strategy.config.adx_length, 14)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.adx_threshold, 20.0)
        self.assertEqual(strategy.config.risk_reward, 2.0)
        self.assertEqual(strategy.config.tp1_ratio, 1.0)
        self.assertEqual(strategy.config.tp2_ratio, 2.0)
        self.assertEqual(strategy.config.trail_atr, 3.0)
        self.assertEqual(strategy.config.notional_fraction, 2.5)

    def test_crossovers_keep_source_direction(self) -> None:
        state = EmaAdxSignalState(ema_length=3, adx_length=2, atr_length=2, adx_threshold=0.0)
        signals = [
            state.update(11.0, 9.0, 10.0),
            state.update(10.0, 8.0, 9.0),
            state.update(9.0, 7.0, 8.0),
            state.update(12.0, 8.0, 11.0),
            state.update(11.0, 7.0, 8.0),
        ]
        self.assertTrue(signals[3] is not None and signals[3].enter_long)
        self.assertTrue(signals[4] is not None and signals[4].enter_short)

    def test_long_exit_plan_preserves_fixed_fractions_and_stop(self) -> None:
        plan = ExitPlan(
            OrderSide.BUY,
            stop=95.0,
            tp1=105.0,
            tp2=110.0,
            trail_distance=15.0,
            trail_activation=115.0,
        )
        self.assertEqual(plan.evaluate(high=106.0, low=100.0), (0.30, False))
        self.assertEqual(plan.evaluate(high=111.0, low=100.0), (0.50, False))
        self.assertEqual(plan.evaluate(high=101.0, low=94.0), (0.0, True))

    def test_short_exit_plan_preserves_fixed_fractions_and_stop(self) -> None:
        plan = ExitPlan(
            OrderSide.SELL,
            stop=105.0,
            tp1=95.0,
            tp2=90.0,
            trail_distance=15.0,
            trail_activation=85.0,
        )
        self.assertEqual(plan.evaluate(high=100.0, low=94.0), (0.30, False))
        self.assertEqual(plan.evaluate(high=100.0, low=89.0), (0.50, False))
        self.assertEqual(plan.evaluate(high=106.0, low=99.0), (0.0, True))


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DynamicTrendEmaAdxMultiLevelTakeProfitConfig(**strategy_values)
        DynamicTrendEmaAdxMultiLevelTakeProfit(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreater(config.tp2_ratio, config.tp1_ratio)

    def test_local_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy("dynamic_trend_following_ema_adx_multi_level_take_profit_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, DynamicTrendEmaAdxMultiLevelTakeProfitConfig)
        self.assertIs(descriptor.strategy_cls, DynamicTrendEmaAdxMultiLevelTakeProfit)

    def test_invalid_tier_order_and_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DynamicTrendEmaAdxMultiLevelTakeProfit(make_config(tp2_ratio=1.0))
        with self.assertRaises(ValueError):
            DynamicTrendEmaAdxMultiLevelTakeProfit(make_config(warmup_days=8))


if __name__ == "__main__":
    unittest.main()
