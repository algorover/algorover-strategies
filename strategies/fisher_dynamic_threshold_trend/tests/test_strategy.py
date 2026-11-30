from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.fisher_dynamic_threshold_trend import FisherDynamicThresholdTrend
from strategies.fisher_dynamic_threshold_trend import FisherDynamicThresholdTrendConfig
from strategies.fisher_dynamic_threshold_trend.strategy import fisher_step
from strategies.fisher_dynamic_threshold_trend.strategy import turning_signal


class FisherRulesTest(unittest.TestCase):
    def test_fisher_step_matches_source_recurrence(self) -> None:
        raw, fisher = fisher_step(
            10.0,
            (1.0, 5.0, 10.0),
            previous_value=0.0,
            previous_fisher=0.0,
        )
        self.assertAlmostEqual(raw or 0.0, 0.33)
        self.assertAlmostEqual(fisher or 0.0, 0.3428282544)

    def test_zero_range_matches_pine_na_and_next_bar_uses_nz(self) -> None:
        self.assertEqual(
            fisher_step(
                5.0,
                (5.0, 5.0),
                previous_value=0.2,
                previous_fisher=0.3,
            ),
            (None, None),
        )
        raw, fisher = fisher_step(
            10.0,
            (5.0, 10.0),
            previous_value=None,
            previous_fisher=None,
        )
        self.assertAlmostEqual(raw or 0.0, 0.33)
        self.assertAlmostEqual(fisher or 0.0, 0.3428282544)

    def test_long_signal_is_a_turn_below_negative_threshold(self) -> None:
        self.assertEqual(turning_signal(-2.7, -2.8, -2.6, threshold=2.6), 1)
        self.assertEqual(turning_signal(-2.5, -2.8, -2.6, threshold=2.6), 0)

    def test_short_signal_is_a_turn_above_positive_threshold(self) -> None:
        self.assertEqual(turning_signal(2.7, 2.8, 2.6, threshold=2.6), -1)
        self.assertEqual(turning_signal(2.5, 2.8, 2.6, threshold=2.6), 0)

    def test_missing_values_follow_source_nz_history_rules(self) -> None:
        self.assertEqual(turning_signal(None, 3.0, 2.0, threshold=2.6), 0)
        self.assertEqual(turning_signal(3.0, None, None, threshold=2.6), 0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.fisher_dynamic_threshold_trend as package

        configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(configs, [FisherDynamicThresholdTrendConfig])
        self.assertEqual(strategies, [FisherDynamicThresholdTrend])


if __name__ == "__main__":
    unittest.main()
