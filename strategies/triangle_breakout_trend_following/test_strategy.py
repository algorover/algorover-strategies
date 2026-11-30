from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.triangle_breakout_trend_following as package
from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from strategies.triangle_breakout_trend_following.strategy import TriangleBreakoutTrendFollowing
from strategies.triangle_breakout_trend_following.strategy import TriangleBreakoutTrendFollowingConfig
from strategies.triangle_breakout_trend_following.strategy import crossed_under
from strategies.triangle_breakout_trend_following.strategy import is_triangle_point
from strategies.triangle_breakout_trend_following.strategy import stop_price


STRATEGIES_ROOT = Path(__file__).resolve().parents[1]


class TriangleBreakoutTrendFollowingTest(unittest.TestCase):
    def test_source_defaults_are_constructible(self) -> None:
        config = TriangleBreakoutTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            num_periods=9,
            fast_ema_period=13,
            slow_ema_period=65,
            trend_ema_period=200,
            stop_loss_percent=5,
            warmup_days=9,
        )
        self.assertEqual(config.num_periods, 9)
        self.assertEqual(config.fast_ema_period, 13)
        self.assertEqual(config.slow_ema_period, 65)
        self.assertEqual(config.stop_loss_percent, 5)

    def test_triangle_point_uses_only_prior_closes_and_strict_bounds(self) -> None:
        previous = [90.0, 95.0, 100.0]
        self.assertTrue(is_triangle_point(previous, low=91.0, high=99.0))
        self.assertFalse(is_triangle_point(previous, low=90.0, high=99.0))
        self.assertFalse(is_triangle_point(previous, low=91.0, high=100.0))
        self.assertFalse(is_triangle_point([], low=91.0, high=99.0))

    def test_crossunder_preserves_pine_boundary(self) -> None:
        self.assertTrue(crossed_under(65.0, 65.0, 64.0, 65.0))
        self.assertTrue(crossed_under(66.0, 65.0, 64.0, 65.0))
        self.assertFalse(crossed_under(64.0, 65.0, 63.0, 65.0))
        self.assertFalse(crossed_under(66.0, 65.0, 65.0, 65.0))
        self.assertFalse(crossed_under(None, None, 64.0, 65.0))

    def test_stop_price_preserves_source_percentage(self) -> None:
        self.assertEqual(stop_price(100.0, 5.0), 95.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [TriangleBreakoutTrendFollowingConfig])
        self.assertEqual(concrete_strategies, [TriangleBreakoutTrendFollowing])

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text(encoding="utf-8"))
        marketplace = json.loads((root / "marketplace.json").read_text(encoding="utf-8"))
        strategy_values = default["strategy"]
        market = default["backtest"]["markets"][0]

        descriptor = resolve_strategy(
            "triangle_breakout_trend_following", strategies_root=STRATEGIES_ROOT
        )
        config = instantiate_config_class(descriptor.config_cls, strategy_values)

        self.assertIsInstance(config, TriangleBreakoutTrendFollowingConfig)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days * 24, config.trend_ema_period)
        self.assertEqual(marketplace["slug"], "triangle-breakout-trend-following")

    def test_discovery_resolves_strategy_package(self) -> None:
        descriptor = resolve_strategy(
            "triangle_breakout_trend_following", strategies_root=STRATEGIES_ROOT
        )
        self.assertIs(descriptor.strategy_cls, TriangleBreakoutTrendFollowing)
        self.assertIs(descriptor.config_cls, TriangleBreakoutTrendFollowingConfig)


if __name__ == "__main__":
    unittest.main()
