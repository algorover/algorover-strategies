from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.bollinger_bands_strategy as package
from strategies.bollinger_bands_strategy.strategy import BollingerBandsStrategy
from strategies.bollinger_bands_strategy.strategy import BollingerBandsStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandsStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandsStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandsStrategy])
        self.assertEqual(package.__all__, ["BollingerBandsStrategy", "BollingerBandsStrategyConfig"])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_strategy", strategies_root=Path(__file__).parents[2])

        self.assertIs(descriptor.strategy_cls, BollingerBandsStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsStrategyConfig)

    def test_default_config_is_a_valid_recommended_preset(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(BollingerBandsStrategyConfig, payload["strategy"])

        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_source_crosses_choose_source_direction(self) -> None:
        target = BollingerBandsStrategy._target_direction

        self.assertEqual(
            target(
                current_direction=-1,
                previous_close=89.0,
                close=92.0,
                previous_upper=110.0,
                upper=111.0,
                previous_lower=90.0,
                lower=91.0,
            ),
            1,
        )
        self.assertEqual(
            target(
                current_direction=1,
                previous_close=111.0,
                close=108.0,
                previous_upper=110.0,
                upper=109.0,
                previous_lower=90.0,
                lower=91.0,
            ),
            -1,
        )

    def test_no_cross_preserves_position_lifecycle(self) -> None:
        self.assertEqual(
            BollingerBandsStrategy._target_direction(
                current_direction=1,
                previous_close=100.0,
                close=101.0,
                previous_upper=110.0,
                upper=111.0,
                previous_lower=90.0,
                lower=91.0,
            ),
            1,
        )

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerBandsStrategy)
        self.assertIn("sizing_snapshot(self, close)", source)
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
