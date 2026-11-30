from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.amacd_all_moving_average_convergence_divergence import __all__
from strategies.amacd_all_moving_average_convergence_divergence.strategy import AmacdAllMovingAverageConvergenceDivergence
from strategies.amacd_all_moving_average_convergence_divergence.strategy import AmacdAllMovingAverageConvergenceDivergenceConfig
from strategies.amacd_all_moving_average_convergence_divergence.strategy import _Amacd
from strategies.amacd_all_moving_average_convergence_divergence.strategy import crossover_action


class CrossoverActionTest(unittest.TestCase):
    def test_opens_long_on_positive_cross_from_flat(self) -> None:
        self.assertEqual(crossover_action(-0.5, 0.25, 0), ("OPEN_LONG", 1))

    def test_opens_short_on_negative_cross_from_flat(self) -> None:
        self.assertEqual(crossover_action(0.5, -0.25, 0), ("OPEN_SHORT", -1))

    def test_opposite_cross_closes_before_reversing(self) -> None:
        self.assertEqual(crossover_action(0.5, -0.25, 1), ("CLOSE_LONG", 0))
        self.assertEqual(crossover_action(-0.5, 0.25, -1), ("CLOSE_SHORT", 0))

    def test_zero_touch_does_not_cross(self) -> None:
        self.assertEqual(crossover_action(0.5, 0.0, 1), (None, 1))


class IndicatorTest(unittest.TestCase):
    def test_default_indicator_initializes_after_all_warmups(self) -> None:
        indicator = _Amacd(12, 26, 9)
        for close in range(34):
            indicator.update_raw(float(close))
        self.assertTrue(indicator.initialized)
        self.assertIsNotNone(indicator.previous_histogram)

    def test_reset_clears_indicator_state(self) -> None:
        indicator = _Amacd(2, 3, 2)
        for close in (1.0, 2.0, 3.0, 4.0, 5.0):
            indicator.update_raw(close)
        indicator.reset()
        self.assertFalse(indicator.initialized)
        self.assertIsNone(indicator.previous_histogram)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "AmacdAllMovingAverageConvergenceDivergence",
                "AmacdAllMovingAverageConvergenceDivergenceConfig",
            ],
        )
        self.assertTrue(issubclass(AmacdAllMovingAverageConvergenceDivergenceConfig, StrategyConfig))
        self.assertTrue(issubclass(AmacdAllMovingAverageConvergenceDivergence, Strategy))


if __name__ == "__main__":
    unittest.main()
