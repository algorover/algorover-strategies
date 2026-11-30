from __future__ import annotations

import unittest

from strategies.alert_alertcondition_strategy_alerts.strategy import SourceState
from strategies.alert_alertcondition_strategy_alerts.strategy import entry_trigger_price
from strategies.alert_alertcondition_strategy_alerts.strategy import exit_prices


class SourcePriceTest(unittest.TestCase):
    def test_entry_distance_uses_ticks_in_signal_direction(self) -> None:
        self.assertEqual(entry_trigger_price(100.0, 0.5, 10.0, 1), 105.0)
        self.assertEqual(entry_trigger_price(100.0, 0.5, 10.0, -1), 95.0)

    def test_profit_distance_uses_ticks_from_fill(self) -> None:
        self.assertEqual(exit_prices(100.0, 0.25, 400.0, 90.0, 1), (90.0, 200.0))
        self.assertEqual(exit_prices(100.0, 0.25, 400.0, 110.0, -1), (110.0, 0.0))

    def test_invalid_side_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            entry_trigger_price(100.0, 1.0, 10.0, 0)


class SourceStateTest(unittest.TestCase):
    def test_pivot_is_confirmed_one_bar_after_center(self) -> None:
        state = SourceState(1, 1, 1)
        state.update(high=3.0, low=2.0, close=2.5)
        state.update(high=5.0, low=1.0, close=4.0)
        state.update(high=4.0, low=2.0, close=3.0)
        self.assertEqual(state._latest_pivot_high, 5.0)
        self.assertEqual(state._latest_pivot_low, 1.0)

    def test_long_cross_requires_k_below_eighty(self) -> None:
        state = SourceState(2, 1, 2)
        bars = [
            (10.0, 0.0, 8.0),
            (10.0, 0.0, 6.0),
            (10.0, 0.0, 4.0),
            (10.0, 0.0, 2.0),
            (10.0, 0.0, 4.0),
        ]
        decisions = [state.update(high=h, low=l, close=c) for h, l, c in bars]
        self.assertFalse(any(item.go_long for item in decisions[:-1]))
        self.assertTrue(decisions[-1].go_long)

    def test_flat_long_cancellation_uses_low_crossunder(self) -> None:
        state = SourceState(2, 1, 2)
        state.stop_long = 5.0
        state._previous_low = 6.0
        state._previous_high = 8.0
        state._previous_stop_long = 5.0
        state._previous_stop_short = 10.0
        decision = state.update(
            high=9.0,
            low=4.0,
            close=6.0,
            previous_position=0,
            current_position=0,
        )
        self.assertTrue(decision.cancel_long)

    def test_long_cancellation_is_disabled_while_long(self) -> None:
        state = SourceState(2, 1, 2)
        state.stop_long = 5.0
        state._previous_low = 6.0
        state._previous_high = 8.0
        state._previous_stop_long = 5.0
        state._previous_stop_short = 10.0
        decision = state.update(
            high=9.0,
            low=4.0,
            close=6.0,
            previous_position=1,
            current_position=1,
        )
        self.assertFalse(decision.cancel_long)


if __name__ == "__main__":
    unittest.main()
