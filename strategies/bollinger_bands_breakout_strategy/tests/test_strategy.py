from __future__ import annotations

import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy

from strategies.bollinger_bands_breakout_strategy.strategy import BollingerBandsBreakoutStrategy
from strategies.bollinger_bands_breakout_strategy.strategy import BollingerBandsBreakoutStrategyConfig
from nautilus_trader.model.objects import Quantity


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandsBreakoutDiscoveryTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, BollingerBandsBreakoutStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsBreakoutStrategyConfig)

    def test_default_config_is_a_valid_recommended_preset(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(BollingerBandsBreakoutStrategyConfig, payload["strategy"])

        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_cross_helpers_match_strict_pine_semantics(self) -> None:
        crossed_above = BollingerBandsBreakoutStrategy._crossed_above
        crossed_below = BollingerBandsBreakoutStrategy._crossed_below

        self.assertTrue(crossed_above(100.0, 100.0, 101.0, 100.5))
        self.assertFalse(crossed_above(100.1, 100.0, 101.0, 100.5))
        self.assertFalse(crossed_above(100.0, 100.0, 100.5, 100.5))
        self.assertTrue(crossed_below(100.0, 100.0, 99.0, 99.5))
        self.assertFalse(crossed_below(99.9, 100.0, 99.0, 99.5))
        self.assertFalse(crossed_below(100.0, 100.0, 99.5, 99.5))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)

    def test_managed_reversal_quantity_obeys_gross_and_reserved_caps(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        config = instantiate_config_class(BollingerBandsBreakoutStrategyConfig, payload["strategy"])
        strategy = BollingerBandsBreakoutStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_breakout_strategy.strategy.sizing_snapshot", return_value=(100000.0, 30000.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(100000.0, 2.0)
        self.assertEqual(quantity.as_double(), 0.6)
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_breakout_strategy.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 1000000.0)),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._position_quantity(100000.0, 2.0))


if __name__ == "__main__":
    unittest.main()
