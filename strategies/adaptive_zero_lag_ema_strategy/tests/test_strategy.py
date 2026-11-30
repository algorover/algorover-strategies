from __future__ import annotations

from pathlib import Path

import math
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.adaptive_zero_lag_ema_strategy.strategy import AdaptiveZeroLagSignal


class AdaptiveZeroLagSignalTest(unittest.TestCase):
    def test_fixed_period_matches_reference_sequence(self) -> None:
        signal = AdaptiveZeroLagSignal(
            period=3,
            adaptive=False,
            gain_limit=0,
            threshold=0.03,
        )
        outputs = [signal.update(value) for value in [10.0, 9.0, 8.0, 9.0, 10.0]]
        self.assertEqual(outputs, [None, None, None, None, None])
        self.assertAlmostEqual(signal.previous_ema, 9.125)
        self.assertAlmostEqual(signal.previous_ec, 8.15625)

    def test_threshold_controls_crossing_signal(self) -> None:
        permissive = AdaptiveZeroLagSignal(
            period=2,
            adaptive=False,
            gain_limit=15,
            threshold=0.0,
        )
        restrictive = AdaptiveZeroLagSignal(
            period=2,
            adaptive=False,
            gain_limit=15,
            threshold=1_000_000.0,
        )
        values = [100.0, 90.0, 110.0, 85.0, 120.0]
        permissive_outputs = [permissive.update(value) for value in values]
        restrictive_outputs = [restrictive.update(value) for value in values]
        self.assertTrue(any(output is not None for output in permissive_outputs))
        self.assertEqual(restrictive_outputs, [None] * len(values))

    def test_adaptive_mode_waits_for_full_ifm_history(self) -> None:
        signal = AdaptiveZeroLagSignal(
            period=20,
            adaptive=True,
            gain_limit=15,
            threshold=0.03,
        )
        for index in range(107):
            self.assertIsNone(signal.update(100.0 + math.sin(index / 5.0)))
        signal.update(100.0 + math.sin(107 / 5.0))
        self.assertEqual(len(signal.deltas), 101)


class DiscoveryTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.adaptive_zero_lag_ema_strategy as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(len(set(concrete_configs)), 1)
        self.assertEqual(len(set(concrete_strategies)), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("adaptive_zero_lag_ema_strategy", strategies_root=Path(__file__).parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "AdaptiveZeroLagEmaStrategy")
        self.assertEqual(resolved.config_cls.__name__, "AdaptiveZeroLagEmaStrategyConfig")


if __name__ == "__main__":
    unittest.main()
