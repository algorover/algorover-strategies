from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_moving_average_crossover_momentum as strategy_package
from strategies.dual_moving_average_crossover_momentum.strategy import (
    DualMovingAverageCrossoverMomentumConfig,
)
from strategies.dual_moving_average_crossover_momentum.strategy import histogram_direction


class HistogramDirectionTest(unittest.TestCase):
    def test_positive_rising_histogram_selects_long(self) -> None:
        self.assertEqual(histogram_direction(0.1, 0.2, None), "LONG")

    def test_positive_falling_histogram_selects_short(self) -> None:
        self.assertEqual(histogram_direction(0.2, 0.1, "LONG"), "SHORT")

    def test_non_positive_histogram_has_no_entry_direction(self) -> None:
        self.assertIsNone(histogram_direction(-0.2, -0.1, "SHORT"))
        self.assertIsNone(histogram_direction(0.1, 0.0, "LONG"))

    def test_equal_histogram_preserves_previous_state(self) -> None:
        self.assertEqual(histogram_direction(0.2, 0.2, "LONG"), "LONG")
        self.assertEqual(histogram_direction(0.2, 0.2, "SHORT"), "SHORT")


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMovingAverageCrossoverMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            order_quantity=1.0,
            warmup_days=40,
        )
        self.assertEqual((config.fast_length, config.slow_length, config.signal_length), (12, 26, 9))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualMovingAverageCrossoverMomentumConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_crossover_momentum", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "DualMovingAverageCrossoverMomentum")
        self.assertEqual(
            descriptor.config_cls.__name__,
            "DualMovingAverageCrossoverMomentumConfig",
        )

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualMovingAverageCrossoverMomentum", "DualMovingAverageCrossoverMomentumConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-moving-average-crossover-momentum")


if __name__ == "__main__":
    unittest.main()
