from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_ema_trend_following as package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_ema_trend_following.strategy import DynamicEmaTrendFollowing
from strategies.dynamic_ema_trend_following.strategy import DynamicEmaTrendFollowingConfig
from strategies.dynamic_ema_trend_following.strategy import _ExitPlan
from strategies.dynamic_ema_trend_following.strategy import contract_quantity
from strategies.dynamic_ema_trend_following.strategy import crossover_signals
from strategies.dynamic_ema_trend_following.strategy import ema_next
from strategies.dynamic_ema_trend_following.strategy import update_exit_plan


class DynamicEmaTrendFollowingTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = DynamicEmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            risk_per_trade=1500.0,
            profit_target=3000.0,
            max_weekly_loss=7500.0,
            ema_short=9,
            ema_long=21,
            vwap_enabled=True,
            contract_size_max=50,
            atr_length=14,
        )

        self.assertEqual(config.risk_per_trade, 1500.0)
        self.assertEqual(config.profit_target, 3000.0)
        self.assertEqual(config.max_weekly_loss, 7500.0)
        self.assertEqual(config.ema_short, 9)
        self.assertEqual(config.ema_long, 21)
        self.assertTrue(config.vwap_enabled)
        self.assertEqual(config.contract_size_max, 50)
        self.assertEqual(config.atr_length, 14)

    def test_signal_direction_and_vwap_filter(self):
        self.assertEqual(
            crossover_signals(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=102.0,
                slow=101.0,
                close=103.0,
                vwap=102.0,
                vwap_enabled=True,
            ),
            (True, False),
        )
        self.assertEqual(
            crossover_signals(
                previous_fast=101.0,
                previous_slow=100.0,
                fast=98.0,
                slow=99.0,
                close=100.0,
                vwap=99.0,
                vwap_enabled=True,
            ),
            (False, False),
        )

    def test_ema_and_asymmetric_contract_sizing(self):
        self.assertAlmostEqual(ema_next(100.0, 110.0, 9), 102.0)
        self.assertEqual(
            contract_quantity(
                risk_per_trade=1500.0,
                atr=10.0,
                contract_size_max=50,
                short=False,
            ),
            15,
        )
        self.assertEqual(
            contract_quantity(
                risk_per_trade=1500.0,
                atr=10.0,
                contract_size_max=50,
                short=True,
            ),
            11,
        )

    def test_atr_trailing_exit_preserves_long_and_short_direction(self):
        long_plan = _ExitPlan(OrderSide.BUY, 90.0, 130.0, 115.0, 5.0)
        long_plan, should_exit = update_exit_plan(long_plan, high=120.0, low=116.0)
        self.assertFalse(should_exit)
        self.assertEqual(long_plan.trailing_stop, 115.0)
        _, should_exit = update_exit_plan(long_plan, high=121.0, low=114.0)
        self.assertTrue(should_exit)

        short_plan = _ExitPlan(OrderSide.SELL, 110.0, 80.0, 90.0, 5.0)
        short_plan, should_exit = update_exit_plan(short_plan, high=92.0, low=88.0)
        self.assertFalse(should_exit)
        self.assertEqual(short_plan.trailing_stop, 93.0)
        _, should_exit = update_exit_plan(short_plan, high=94.0, low=87.0)
        self.assertTrue(should_exit)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicEmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_short, config.ema_long)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_long)

    def test_discovery_and_package_exports(self):
        resolved = resolve_strategy(
            "dynamic_ema_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls, DynamicEmaTrendFollowing)
        self.assertEqual(resolved.config_cls, DynamicEmaTrendFollowingConfig)

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [DynamicEmaTrendFollowingConfig])
        self.assertEqual(strategies, [DynamicEmaTrendFollowing])


if __name__ == "__main__":
    unittest.main()
