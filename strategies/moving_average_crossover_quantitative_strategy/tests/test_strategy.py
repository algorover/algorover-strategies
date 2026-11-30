from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import moving_average_crossover_quantitative_strategy as strategy_package
from strategies.moving_average_crossover_quantitative_strategy.strategy import MovingAverageCrossoverQuantitativeStrategyConfig
from strategies.moving_average_crossover_quantitative_strategy.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_condition_preserves_simplified_original_ternary(self) -> None:
        self.assertEqual(fmz_signal(101.0, 100.0, -4.999), "LONG")
        self.assertIsNone(fmz_signal(101.0, 100.0, -5.0))
        self.assertEqual(fmz_signal(101.0, 100.0, 6.0), "LONG")

    def test_short_condition_preserves_simplified_original_ternary(self) -> None:
        self.assertEqual(fmz_signal(99.0, 100.0, 4.999), "SHORT")
        self.assertIsNone(fmz_signal(99.0, 100.0, 5.0))
        self.assertEqual(fmz_signal(99.0, 100.0, -6.0), "SHORT")

    def test_equal_close_has_no_signal(self) -> None:
        self.assertIsNone(fmz_signal(100.0, 100.0, 0.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MovingAverageCrossoverQuantitativeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            macd_length=9,
            ema_length=13,
            order_quantity=1.0,
            warmup_days=30,
        )
        self.assertEqual(
            (config.fast_length, config.slow_length, config.macd_length, config.ema_length),
            (12, 26, 9, 13),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MovingAverageCrossoverQuantitativeStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(
            config.warmup_days,
            config.fast_length + config.macd_length - 1,
        )

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("moving_average_crossover_quantitative_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(
            descriptor.strategy_cls.__name__,
            "MovingAverageCrossoverQuantitativeStrategy",
        )
        self.assertEqual(
            descriptor.config_cls.__name__,
            "MovingAverageCrossoverQuantitativeStrategyConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            [
                "MovingAverageCrossoverQuantitativeStrategy",
                "MovingAverageCrossoverQuantitativeStrategyConfig",
            ],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "moving-average-crossover-quantitative-strategy")

    def test_all_python_sources_are_english_only(self) -> None:
        package = Path(__file__).parents[1]
        for path in package.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            self.assertFalse(any("\u4e00" <= character <= "\u9fff" for character in source), path)


if __name__ == "__main__":
    unittest.main()
