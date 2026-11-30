from __future__ import annotations

import unittest

from strategies.ehma_range_strategy.strategy import BorsermanEma
from strategies.ehma_range_strategy.strategy import EhmaRangeSignal
from strategies.ehma_range_strategy.strategy import position_action


class BorsermanEmaTest(unittest.TestCase):
    def test_uses_the_source_zero_seed(self) -> None:
        average = BorsermanEma(3.0)
        self.assertEqual(average.update(10.0), 5.0)
        self.assertEqual(average.update(10.0), 7.5)

    def test_accepts_fractional_outer_length(self) -> None:
        average = BorsermanEma(3.5)
        self.assertAlmostEqual(average.alpha, 2.0 / 4.5)


class EhmaRangeSignalTest(unittest.TestCase):
    def test_matches_recursive_ehma_equation(self) -> None:
        signal = EhmaRangeSignal(period=4, range_width=0.02)
        state = signal.update(100.0)
        half = (2.0 / 3.0) * 100.0
        full = (2.0 / 5.0) * 100.0
        expected = (2.0 / 3.0) * (2.0 * half - full)
        self.assertAlmostEqual(signal.ehma, expected)
        self.assertEqual(state, "LONG")

    def test_emits_upper_lower_and_inside_range_states(self) -> None:
        signal = EhmaRangeSignal(period=4, range_width=0.02)
        self.assertEqual(signal.update(100.0), "LONG")
        for _ in range(50):
            state = signal.update(100.0)
        self.assertIsNone(state)
        self.assertEqual(signal.update(10.0), "SHORT")

    def test_rejects_invalid_numeric_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "Period must be positive"):
            EhmaRangeSignal(period=0, range_width=0.02)
        with self.assertRaisesRegex(ValueError, "Range width cannot be negative"):
            EhmaRangeSignal(period=180, range_width=-0.01)


class PositionActionTest(unittest.TestCase):
    def test_both_mode_reverses_only_on_opposite_range(self) -> None:
        self.assertIsNone(position_action("Both", "LONG", "LONG"))
        self.assertEqual(position_action("Both", "SHORT", "LONG"), "SHORT")
        self.assertEqual(position_action("Both", "LONG", "FLAT"), "LONG")

    def test_single_side_modes_close_without_reversing(self) -> None:
        self.assertEqual(position_action("Long", "SHORT", "LONG"), "CLOSE")
        self.assertIsNone(position_action("Long", "SHORT", "FLAT"))
        self.assertEqual(position_action("Short", "LONG", "SHORT"), "CLOSE")
        self.assertIsNone(position_action("Short", "LONG", "FLAT"))


if __name__ == "__main__":
    unittest.main()
