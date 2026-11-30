from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_dual_moving_average_crossover as strategy_package
from strategies.macd_dual_moving_average_crossover.strategy import MacdDualMovingAverageCrossoverConfig
from strategies.macd_dual_moving_average_crossover.strategy import exit_levels
from strategies.macd_dual_moving_average_crossover.strategy import signal_direction


class SignalRulesTest(unittest.TestCase):
    def test_macd_crosses_preserve_long_and_short_directions(self) -> None:
        self.assertEqual(signal_direction(-1.0, -0.5, 0.2, 0.1), "LONG")
        self.assertEqual(signal_direction(1.0, 0.5, -0.2, -0.1), "SHORT")
        self.assertIsNone(signal_direction(0.1, 0.0, 0.2, 0.1))

    def test_exit_levels_preserve_previous_bar_stops_and_shared_target_formula(self) -> None:
        self.assertEqual(exit_levels(100.0, 95.0, 106.0, 4.0, "LONG"), (95.0, 120.0))
        self.assertEqual(exit_levels(100.0, 95.0, 106.0, 4.0, "SHORT"), (106.0, 120.0))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdDualMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=12,
            slow_period=26,
            signal_period=9,
            reward_multiplier=4.0,
            trade_size=1.0,
            warmup_days=40,
        )
        self.assertEqual(config.fast_period, 12)
        self.assertEqual(config.slow_period, 26)
        self.assertEqual(config.signal_period, 9)
        self.assertEqual(config.reward_multiplier, 4.0)
        self.assertEqual(config.trade_size, 1.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdDualMovingAverageCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days, config.slow_period + config.signal_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_dual_moving_average_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdDualMovingAverageCrossover")
        self.assertEqual(descriptor.config_cls.__name__, "MacdDualMovingAverageCrossoverConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdDualMovingAverageCrossover", "MacdDualMovingAverageCrossoverConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-dual-moving-average-crossover")


if __name__ == "__main__":
    unittest.main()
