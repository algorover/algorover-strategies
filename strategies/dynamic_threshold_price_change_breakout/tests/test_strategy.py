from __future__ import annotations

import importlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_threshold_price_change_breakout import DynamicThresholdPriceChangeBreakout
from strategies.dynamic_threshold_price_change_breakout import DynamicThresholdPriceChangeBreakoutConfig
from strategies.dynamic_threshold_price_change_breakout.strategy import _PriceChangeSignal
from strategies.dynamic_threshold_price_change_breakout.strategy import _evaluate_conditions


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicThresholdPriceChangeBreakoutTest(unittest.TestCase):
    def test_source_defaults_construct_config_explicitly(self) -> None:
        config = DynamicThresholdPriceChangeBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            change_threshold=0.1,
            stop_lookback=6,
            warmup_days=7,
        )
        strategy = DynamicThresholdPriceChangeBreakout(config)
        self.assertEqual(strategy.config.change_threshold, 0.1)
        self.assertEqual(strategy.config.stop_lookback, 6)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        config = DynamicThresholdPriceChangeBreakoutConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, config.stop_lookback)

    def test_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("dynamic_threshold_price_change_breakout")
        self.assertIs(resolved.strategy_cls, DynamicThresholdPriceChangeBreakout)
        self.assertIs(resolved.config_cls, DynamicThresholdPriceChangeBreakoutConfig)

    def test_price_change_preserves_source_direction_and_threshold_units(self) -> None:
        signal = _PriceChangeSignal(stop_lookback=6)
        first = signal.update(low=95.0, close=100.0)
        positive = signal.update(low=105.0, close=110.0)
        negative = signal.update(low=88.0, close=88.0)
        self.assertIsNone(first.price_change)
        self.assertAlmostEqual(positive.price_change, 0.1)
        self.assertAlmostEqual(negative.price_change, -0.2)

    def test_negative_threshold_closes_long_without_opening_short(self) -> None:
        buy, close = _evaluate_conditions(
            price_change=-0.1,
            threshold=0.1,
            source_position=1,
        )
        self.assertFalse(buy)
        self.assertTrue(close)

        buy_while_flat, close_while_flat = _evaluate_conditions(
            price_change=-0.1,
            threshold=0.1,
            source_position=-1,
        )
        self.assertFalse(buy_while_flat)
        self.assertFalse(close_while_flat)

    def test_stop_candidate_includes_signal_bar_and_last_six_lows(self) -> None:
        signal = _PriceChangeSignal(stop_lookback=6)
        snapshot = None
        for low in [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 11.0]:
            snapshot = signal.update(low=low, close=100.0)
        assert snapshot is not None
        self.assertEqual(snapshot.stop_candidate, 5.0)


class MarketplaceInstallContractTest(unittest.TestCase):
    def test_loads_when_installed_under_marketplace_slug(self) -> None:
        installed_name = "dynamic_threshold_price_change_breakout_06f5952d"
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "strategies"
            shutil.copytree(
                source,
                root / installed_name,
                ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".descriptor"),
            )
            (root / "__init__.py").write_text("", encoding="utf-8")
            saved = {
                key: sys.modules.pop(key)
                for key in list(sys.modules)
                if key == "strategies" or key.startswith("strategies.")
            }
            sys.path.insert(0, str(root.parent))
            try:
                importlib.invalidate_caches()
                module = importlib.import_module(f"strategies.{installed_name}")
                self.assertEqual(
                    module.DynamicThresholdPriceChangeBreakout.__name__,
                    "DynamicThresholdPriceChangeBreakout",
                )
                self.assertEqual(
                    module.DynamicThresholdPriceChangeBreakout.__module__,
                    f"strategies.{installed_name}.strategy",
                )
            finally:
                sys.path.remove(str(root.parent))
                for key in list(sys.modules):
                    if key == "strategies" or key.startswith("strategies."):
                        del sys.modules[key]
                sys.modules.update(saved)
                importlib.invalidate_caches()


if __name__ == "__main__":
    unittest.main()
