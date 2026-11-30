from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import smk_ultra_trend_dual_moving_average_crossover as strategy_package
from strategies.smk_ultra_trend_dual_moving_average_crossover.strategy import (
    SmkUltraTrendDualMovingAverageCrossoverConfig,
)
from strategies.smk_ultra_trend_dual_moving_average_crossover.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_bullish_crossover_enters_only_when_flat(self) -> None:
        self.assertEqual(fmz_signal(9.0, 10.0, 11.0, 10.0, "FLAT"), "ENTER_LONG")
        self.assertIsNone(fmz_signal(9.0, 10.0, 11.0, 10.0, "LONG"))

    def test_mismatched_close_id_leaves_long_open_on_bearish_crossunder(self) -> None:
        self.assertIsNone(fmz_signal(11.0, 10.0, 9.0, 10.0, "LONG"))
        self.assertIsNone(fmz_signal(11.0, 10.0, 9.0, 10.0, "FLAT"))

    def test_touching_without_strict_cross_has_no_signal(self) -> None:
        self.assertIsNone(fmz_signal(9.0, 10.0, 10.0, 10.0, "FLAT"))
        self.assertIsNone(fmz_signal(11.0, 10.0, 10.0, 10.0, "LONG"))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = SmkUltraTrendDualMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=5,
            slow_period=20,
            pivot_length=5,
            order_quantity=1.0,
            warmup_days=30,
        )
        self.assertEqual((config.fast_period, config.slow_period), (5, 20))
        self.assertEqual(config.pivot_length, 5)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = SmkUltraTrendDualMovingAverageCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("smk_ultra_trend_dual_moving_average_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "SmkUltraTrendDualMovingAverageCrossover",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "SmkUltraTrendDualMovingAverageCrossoverConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "SmkUltraTrendDualMovingAverageCrossover",
                "SmkUltraTrendDualMovingAverageCrossoverConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "smk-ultra-trend-dual-moving-average-crossover")


if __name__ == "__main__":
    unittest.main()
