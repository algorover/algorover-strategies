from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_range_breakout_strategy as package
from strategies.dynamic_range_breakout_strategy.strategy import DynamicRangeBreakoutStrategy
from strategies.dynamic_range_breakout_strategy.strategy import DynamicRangeBreakoutStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicRangeBreakoutStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dynamic_range_breakout_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dynamic_range_breakout_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [DynamicRangeBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [DynamicRangeBreakoutStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("dynamic_range_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DynamicRangeBreakoutStrategy)
        self.assertIs(descriptor.config_cls, DynamicRangeBreakoutStrategyConfig)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicRangeBreakoutStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            capital_percent=100.0,
            length=25,
            bollinger_multiplier=2.0,
            use_body_filter=False,
            use_color_filter=False,
            body_period=10,
            max_entries=10,
            from_year=1900,
            from_month=1,
            from_day=1,
            to_year=2100,
            to_month=12,
            to_day=31,
        )

        self.assertEqual(config.capital_percent, 100.0)
        self.assertEqual(config.length, 25)
        self.assertFalse(config.use_body_filter)
        self.assertFalse(config.use_color_filter)
        self.assertEqual(config.max_entries, 10)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DynamicRangeBreakoutStrategyConfig, payload["strategy"])

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, max(config.length, config.body_period))
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_lower_band_uses_population_standard_deviation(self) -> None:
        lower = DynamicRangeBreakoutStrategy._lower_band((1.0, 2.0, 3.0), 2.0)

        self.assertAlmostEqual(lower, 0.36700683814454793)

    def test_source_quantity_uses_equity_percentage(self) -> None:
        quantity = DynamicRangeBreakoutStrategy._source_quantity(100_000.0, 50_000.0, 100.0)

        self.assertEqual(quantity, 2.0)

    def test_default_filters_allow_lower_band_break(self) -> None:
        entry, exit_signal = DynamicRangeBreakoutStrategy._signal_flags(
            low=89.0,
            lower=90.0,
            open_price=100.0,
            close=101.0,
            body=1.0,
            average_body=4.0,
            use_body_filter=False,
            use_color_filter=False,
        )

        self.assertTrue(entry)
        self.assertFalse(exit_signal)

    def test_enabled_filters_and_bullish_body_exit_match_source(self) -> None:
        entry, exit_signal = DynamicRangeBreakoutStrategy._signal_flags(
            low=89.0,
            lower=90.0,
            open_price=100.0,
            close=103.0,
            body=3.0,
            average_body=4.0,
            use_body_filter=True,
            use_color_filter=True,
        )

        self.assertFalse(entry)
        self.assertTrue(exit_signal)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
