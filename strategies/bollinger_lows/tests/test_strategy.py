from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.bollinger_lows as package
from strategies.bollinger_lows.strategy import _BollingerLowsModel
from strategies.bollinger_lows.strategy import BollingerLowsStrategy
from strategies.bollinger_lows.strategy import BollingerLowsStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerLowsStrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        self.config = instantiate_config_class(BollingerLowsStrategyConfig, payload["strategy"])

    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_lows")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_lows")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [BollingerLowsStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerLowsStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_lows", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, BollingerLowsStrategy)
        self.assertIs(descriptor.config_cls, BollingerLowsStrategyConfig)

    def test_defaults_preserve_source_numbers_and_bar_spec(self) -> None:
        self.assertEqual(self.config.bollinger_length, 4)
        self.assertEqual(self.config.bollinger_multiplier, 2.0)
        self.assertEqual(self.config.event_window, 100)
        self.assertEqual(self.config.shadow_window, 28)
        self.assertEqual(self.config.shadow_smoothing, 14)
        self.assertEqual(self.config.trend_ema_length, 20)
        self.assertEqual(self.config.atr_period, 20)
        self.assertEqual(self.config.reversal_factor, 0.001)
        self.assertTrue(str(self.config.bar_type).endswith("4-HOUR-LAST-EXTERNAL"))

    def test_final_crosses_keep_source_direction_and_priority(self) -> None:
        model = _BollingerLowsModel(self.config)
        model.previous_v = 9.0
        model.previous_lowb = 10.0
        self.assertTrue(model._crossed_above(model.previous_v, 11.0, model.previous_lowb, 10.0))
        model.previous_v = 11.0
        model.previous_highb = 10.0
        self.assertTrue(model._crossed_below(model.previous_v, 9.0, model.previous_highb, 10.0))

    def test_model_warms_without_emitting_invalid_values(self) -> None:
        model = _BollingerLowsModel(self.config)
        signals = [
            model.update(open_=100.0 + index, high=102.0 + index, low=99.0 + index, close=101.0 + index)
            for index in range(30)
        ]
        self.assertEqual(signals, [0] * 30)

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerLowsStrategy)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_direction", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
