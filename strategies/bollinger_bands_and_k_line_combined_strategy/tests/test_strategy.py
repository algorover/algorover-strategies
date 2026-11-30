from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_bands_and_k_line_combined_strategy as package
from strategies.bollinger_bands_and_k_line_combined_strategy.strategy import _BarState
from strategies.bollinger_bands_and_k_line_combined_strategy.strategy import BollingerBandsKLineCombinedStrategy
from strategies.bollinger_bands_and_k_line_combined_strategy.strategy import BollingerBandsKLineCombinedStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def state(
    open_price: float,
    high: float,
    low: float,
    close: float,
    upper: float,
    lower: float,
) -> _BarState:
    """Build one deterministic bar and band state for signal tests."""
    return _BarState(open_price, high, low, close, upper, lower)


class BollingerBandsKLineCombinedStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_and_k_line_combined_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_and_k_line_combined_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandsKLineCombinedStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandsKLineCombinedStrategy])
        self.assertEqual(
            package.__all__,
            ["BollingerBandsKLineCombinedStrategy", "BollingerBandsKLineCombinedStrategyConfig"],
        )

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_and_k_line_combined_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, BollingerBandsKLineCombinedStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsKLineCombinedStrategyConfig)

    def test_default_config_preserves_source_values_and_bar_spec(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(BollingerBandsKLineCombinedStrategyConfig, payload["strategy"])

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 2.5)
        self.assertEqual(config.trade_size, 1.0)
        self.assertEqual(config.shadow_percent, 75.0)
        self.assertEqual(config.long_exit_factor, 0.9985)
        self.assertEqual(config.short_exit_factor, 1.0015)
        self.assertEqual(config.exit_percent, 1.0)
        self.assertEqual(config.warmup_days, 1)
        self.assertTrue(str(config.bar_type).endswith("3-MINUTE-LAST-EXTERNAL"))

    def test_long_entry_accepts_bullish_engulfing_and_either_cross_direction(self) -> None:
        previous = state(10.0, 11.0, 9.0, 9.5, 12.0, 8.5)
        current = state(9.4, 11.2, 8.0, 10.5, 12.2, 8.5)

        long_entry, short_entry = BollingerBandsKLineCombinedStrategy._entry_signals(
            previous,
            current,
            shadow_percent=75.0,
        )

        self.assertTrue(long_entry)
        self.assertFalse(short_entry)

    def test_long_lower_shadow_uses_strict_seventy_five_percent_threshold(self) -> None:
        exact = state(10.0, 11.0, 7.0, 10.0, 12.0, 8.0)
        above = state(10.0, 11.0, 6.9, 10.0, 12.0, 8.0)

        self.assertFalse(BollingerBandsKLineCombinedStrategy._long_lower_shadow(exact, 75.0))
        self.assertTrue(BollingerBandsKLineCombinedStrategy._long_lower_shadow(above, 75.0))

    def test_short_rule_preserves_source_not_bullish_condition(self) -> None:
        previous = state(10.0, 10.5, 9.0, 10.0, 10.2, 8.5)
        current = state(10.1, 11.2, 9.8, 11.0, 10.8, 8.7)

        long_entry, short_entry = BollingerBandsKLineCombinedStrategy._entry_signals(
            previous,
            current,
            shadow_percent=75.0,
        )

        self.assertFalse(long_entry)
        self.assertTrue(short_entry)

    def test_exit_signals_preserve_adjusted_band_crossunder_orientation(self) -> None:
        long_previous = state(10.0, 12.0, 8.0, 11.0, 10.5, 9.0)
        long_current = state(10.5, 11.0, 9.0, 9.5, 10.0, 9.2)

        long_exit, _ = BollingerBandsKLineCombinedStrategy._exit_signals(
            long_previous,
            long_current,
            long_factor=0.9985,
            short_factor=1.0015,
        )
        short_previous = state(9.0, 10.0, 8.0, 8.9, 10.5, 9.0)
        short_current = state(9.0, 10.0, 8.5, 9.7, 10.6, 9.6)
        _, short_exit = BollingerBandsKLineCombinedStrategy._exit_signals(
            short_previous,
            short_current,
            long_factor=0.9985,
            short_factor=1.0015,
        )

        self.assertTrue(long_exit)
        self.assertTrue(short_exit)

    def test_python_sources_are_ascii_only(self) -> None:
        for source_path in PACKAGE_ROOT.rglob("*.py"):
            source_text = source_path.read_text(encoding="utf-8")
            self.assertTrue(source_text.isascii(), source_path)

    def test_managed_reversal_size_is_gated_by_filled_and_reserved_exposure(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        config = instantiate_config_class(BollingerBandsKLineCombinedStrategyConfig, payload["strategy"])
        strategy = BollingerBandsKLineCombinedStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_and_k_line_combined_strategy.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(100000.0, 1.0)
        self.assertEqual(quantity.as_double(), 1.0)
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_and_k_line_combined_strategy.strategy.sizing_snapshot", return_value=(100000.0, 1000000.0, 0.0)),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._position_quantity(100000.0, 2.0))


if __name__ == "__main__":
    unittest.main()
