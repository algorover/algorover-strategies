from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.bollinger_bands_stochastic_oscillator_strategy as package
from strategies.bollinger_bands_stochastic_oscillator_strategy.strategy import BollingerBandsStochasticOscillatorStrategy
from strategies.bollinger_bands_stochastic_oscillator_strategy.strategy import BollingerBandsStochasticOscillatorStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandsStochasticOscillatorStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.bollinger_bands_stochastic_oscillator_strategy",
            )
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.bollinger_bands_stochastic_oscillator_strategy",
            )
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [BollingerBandsStochasticOscillatorStrategyConfig])
        self.assertEqual(strategies, [BollingerBandsStochasticOscillatorStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_stochastic_oscillator_strategy", strategies_root=Path(__file__).parents[2])

        self.assertIs(descriptor.strategy_cls, BollingerBandsStochasticOscillatorStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsStochasticOscillatorStrategyConfig)

    def test_default_config_preserves_source_inputs_and_daily_bars(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(
            BollingerBandsStochasticOscillatorStrategyConfig,
            payload["strategy"],
        )

        self.assertEqual(config.length, 8)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.max_total_exposure_fraction, 0.6)
        self.assertEqual(config.warmup_days, 34)
        self.assertTrue(str(config.bar_type).endswith("1-DAY-LAST-EXTERNAL"))

    def test_band_crosses_match_strict_pine_semantics(self) -> None:
        crossed_above = BollingerBandsStochasticOscillatorStrategy._crossed_above
        crossed_below = BollingerBandsStochasticOscillatorStrategy._crossed_below

        self.assertTrue(crossed_above(100.0, 100.0, 101.0, 100.5))
        self.assertFalse(crossed_above(100.1, 100.0, 101.0, 100.5))
        self.assertFalse(crossed_above(100.0, 100.0, 100.5, 100.5))
        self.assertTrue(crossed_below(100.0, 100.0, 99.0, 99.5))
        self.assertFalse(crossed_below(99.9, 100.0, 99.0, 99.5))
        self.assertFalse(crossed_below(100.0, 100.0, 99.5, 99.5))

    def test_opposite_band_signals_reverse_and_other_bars_hold(self) -> None:
        target = BollingerBandsStochasticOscillatorStrategy._target_direction
        common = {
            "previous_close": 100.0,
            "previous_upper": 110.0,
            "upper": 110.5,
            "previous_lower": 90.0,
            "lower": 89.5,
        }

        self.assertEqual(target(current_direction=-1, close=111.0, **common), 1)
        self.assertEqual(target(current_direction=1, close=89.0, **common), -1)
        self.assertEqual(target(current_direction=1, close=100.0, **common), 1)
        self.assertEqual(target(current_direction=-1, close=100.0, **common), -1)

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerBandsStochasticOscillatorStrategy)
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
