from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.dakelax_xrpusdt_bollinger_mean_reversion as package
from strategies.dakelax_xrpusdt_bollinger_mean_reversion.strategy import DakelaxBollingerMeanReversionStrategy
from strategies.dakelax_xrpusdt_bollinger_mean_reversion.strategy import DakelaxBollingerMeanReversionStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DakelaxBollingerMeanReversionStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dakelax_xrpusdt_bollinger_mean_reversion")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dakelax_xrpusdt_bollinger_mean_reversion")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [DakelaxBollingerMeanReversionStrategyConfig])
        self.assertEqual(concrete_strategies, [DakelaxBollingerMeanReversionStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("dakelax_xrpusdt_bollinger_mean_reversion", strategies_root=PACKAGE_ROOT.parent)

        self.assertIs(descriptor.strategy_cls, DakelaxBollingerMeanReversionStrategy)
        self.assertIs(descriptor.config_cls, DakelaxBollingerMeanReversionStrategyConfig)

    def test_defaults_preserve_source_inputs_and_daily_bars(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DakelaxBollingerMeanReversionStrategyConfig, payload["strategy"])

        self.assertEqual(config.order_fraction, 0.01)
        self.assertEqual(config.length, 20)
        self.assertEqual(config.upper_multiplier, 1.5)
        self.assertEqual(config.lower_multiplier, 2.2)
        self.assertEqual(config.warmup_days, 30)
        self.assertTrue(str(config.bar_type).endswith("1-DAY-LAST-EXTERNAL"))

    def test_asymmetric_bands_preserve_source_multipliers(self) -> None:
        upper, lower = DakelaxBollingerMeanReversionStrategy._asymmetric_bands(
            middle=100.0,
            unit_upper=104.0,
            unit_lower=96.0,
            upper_multiplier=1.5,
            lower_multiplier=2.2,
        )

        self.assertEqual(upper, 106.0)
        self.assertAlmostEqual(lower, 91.2)

    def test_signal_actions_preserve_accumulation_and_flattening(self) -> None:
        action = DakelaxBollingerMeanReversionStrategy._signal_action

        self.assertEqual(action(close=91.0, upper=106.0, lower=91.2, is_long=False), 1)
        self.assertEqual(action(close=91.0, upper=106.0, lower=91.2, is_long=True), 1)
        self.assertEqual(action(close=107.0, upper=106.0, lower=91.2, is_long=True), -1)
        self.assertEqual(action(close=107.0, upper=106.0, lower=91.2, is_long=False), 0)

    def test_signal_boundaries_remain_strict(self) -> None:
        action = DakelaxBollingerMeanReversionStrategy._signal_action

        self.assertEqual(action(close=91.2, upper=106.0, lower=91.2, is_long=True), 0)
        self.assertEqual(action(close=106.0, upper=106.0, lower=91.2, is_long=True), 0)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_timeout_precedes_indicator_ready_and_orders():
    strategy=SimpleNamespace(instrument=object(),config=SimpleNamespace(bar_type='bar',instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _:False),_held_bars=29,
        bollinger=SimpleNamespace(initialized=False),cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._holding_limit_reached=MethodType(DakelaxBollingerMeanReversionStrategy._holding_limit_reached,strategy)
    DakelaxBollingerMeanReversionStrategy.on_bar(strategy,SimpleNamespace(bar_type='bar'))
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
