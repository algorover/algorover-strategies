from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_rsi_multi_timeframe import EmaRsiMultiTimeframeConfig
from strategies.ema_rsi_multi_timeframe import EmaRsiMultiTimeframeStrategy
from strategies.ema_rsi_multi_timeframe.strategy import SourceAtr
from strategies.ema_rsi_multi_timeframe.strategy import SourceRsi
from strategies.ema_rsi_multi_timeframe.strategy import crossover_direction
from strategies.ema_rsi_multi_timeframe.strategy import source_entry_quantity
from strategies.ema_rsi_multi_timeframe.strategy import source_exit_levels


class SourceBehaviorTest(unittest.TestCase):
    def test_crosses_preserve_source_direction(self) -> None:
        self.assertEqual(crossover_direction(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(crossover_direction(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(crossover_direction(99.0, 100.0, 100.0, 100.0), 0)

    def test_repeated_entry_ids_resolve_in_source_order(self) -> None:
        self.assertEqual(source_entry_quantity(1, 50.0, 100.0, 1.0), 1.0)
        self.assertEqual(source_entry_quantity(1, 25.0, 100.0, 1.0), 100.0)
        self.assertEqual(source_entry_quantity(1, 20.0, 100.0, 1.0), 0.0)
        self.assertEqual(source_entry_quantity(-1, 29.0, 100.0, 1.0), 1.0)
        self.assertEqual(source_entry_quantity(-1, 40.0, 100.0, 1.0), 100.0)
        self.assertEqual(source_entry_quantity(-1, 50.0, 100.0, 1.0), 0.0)

    def test_atr_exit_levels_preserve_asymmetric_multipliers(self) -> None:
        self.assertEqual(source_exit_levels(1, 110.0, 100.0, 5.0, 2.0, 3.0), (90.0, 120.0))
        self.assertEqual(source_exit_levels(-1, 110.0, 100.0, 5.0, 2.0, 3.0), (125.0, 85.0))

    def test_source_indicators_use_pine_wilder_seeding(self) -> None:
        rsi = SourceRsi(3)
        atr = SourceAtr(3)
        closes = [10.0, 11.0, 10.0, 12.0]
        for close in closes:
            rsi.update(close)
            atr.update(close + 1.0, close - 1.0, close)
        self.assertAlmostEqual(rsi.value or 0.0, 75.0)
        self.assertAlmostEqual(atr.value or 0.0, 7.0 / 3.0)


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = EmaRsiMultiTimeframeConfig(**strategy)
        self.assertLess(config.short_sma_period, config.long_sma_period)
        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])

    def test_discovery_resolves_exact_package_exports(self) -> None:
        descriptor = resolve_strategy(
            "ema_rsi_multi_timeframe", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, EmaRsiMultiTimeframeConfig)
        self.assertIs(descriptor.strategy_cls, EmaRsiMultiTimeframeStrategy)


if __name__ == "__main__":
    unittest.main()
