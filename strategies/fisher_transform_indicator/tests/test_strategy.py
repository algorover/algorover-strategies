from __future__ import annotations

import unittest
from math import log

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.fisher_transform_indicator import FisherTransformIndicatorConfig
from strategies.fisher_transform_indicator import FisherTransformIndicatorStrategy
from strategies.fisher_transform_indicator.strategy import FisherTransform
from strategies.fisher_transform_indicator.strategy import position_signal


class FisherTransformTest(unittest.TestCase):
    def test_recursive_values_match_source_formula(self) -> None:
        indicator = FisherTransform(length=3)
        self.assertIsNone(indicator.update(10.0))
        first = indicator.update(11.0)
        self.assertIsNotNone(first)
        assert first is not None
        expected_normalized = 0.33
        expected = 0.5 * log((1.0 + expected_normalized) / (1.0 - expected_normalized))
        self.assertAlmostEqual(first, expected)

        second = indicator.update(12.0)
        self.assertIsNotNone(second)
        assert second is not None
        next_normalized = 0.33 + 0.67 * expected_normalized
        next_expected = 0.5 * log((1.0 + next_normalized) / (1.0 - next_normalized)) + 0.5 * expected
        self.assertAlmostEqual(second, next_expected)

    def test_flat_range_matches_source_undefined_value(self) -> None:
        indicator = FisherTransform(length=10)
        self.assertIsNone(indicator.update(100.0))
        self.assertIsNone(indicator.value)


class PositionSignalTest(unittest.TestCase):
    def test_positive_and_negative_values_select_source_direction(self) -> None:
        self.assertEqual(position_signal(0.1, 0, False), 1)
        self.assertEqual(position_signal(-0.1, 1, False), -1)

    def test_zero_or_undefined_value_holds_previous_direction(self) -> None:
        self.assertEqual(position_signal(0.0, 1, False), 1)
        self.assertEqual(position_signal(None, -1, False), -1)

    def test_reverse_mode_inverts_non_flat_direction(self) -> None:
        self.assertEqual(position_signal(0.1, 0, True), -1)
        self.assertEqual(position_signal(-0.1, 0, True), 1)
        self.assertEqual(position_signal(None, -1, True), -1)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.fisher_transform_indicator as package

        self.assertEqual(
            package.__all__,
            [
                "FisherTransformIndicatorConfig",
                "FisherTransformIndicatorStrategy",
            ],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "fisher_transform_indicator",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, FisherTransformIndicatorConfig)
        self.assertIs(descriptor.strategy_cls, FisherTransformIndicatorStrategy)


if __name__ == "__main__":
    unittest.main()
