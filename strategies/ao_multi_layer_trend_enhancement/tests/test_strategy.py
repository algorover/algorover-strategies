from __future__ import annotations

import unittest
from collections import deque

from strategies.ao_multi_layer_trend_enhancement.strategy import PineEma
from strategies.ao_multi_layer_trend_enhancement.strategy import PineSmma
from strategies.ao_multi_layer_trend_enhancement.strategy import SourceState
from strategies.ao_multi_layer_trend_enhancement.strategy import ao_saucer_signal
from strategies.ao_multi_layer_trend_enhancement.strategy import pivot_high
from strategies.ao_multi_layer_trend_enhancement.strategy import pivot_low


class SourceIndicatorTest(unittest.TestCase):
    def test_ema_and_smma_use_source_seeds_and_recursions(self) -> None:
        ema = PineEma(3)
        smma = PineSmma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(smma.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertIsNone(smma.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(smma.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)
        self.assertAlmostEqual(smma.update(4.0) or 0.0, 8.0 / 3.0)

    def test_fractals_are_confirmed_at_the_five_bar_center(self) -> None:
        self.assertEqual(pivot_high(deque([1.0, 2.0, 5.0, 4.0, 3.0], maxlen=5)), 5.0)
        self.assertIsNone(pivot_high(deque([1.0, 5.0, 4.0, 3.0, 2.0], maxlen=5)))
        self.assertEqual(pivot_low(deque([5.0, 4.0, 1.0, 2.0, 3.0], maxlen=5)), 1.0)
        self.assertIsNone(pivot_low(deque([5.0, 1.0, 2.0, 3.0, 4.0], maxlen=5)))


class SourceSignalTest(unittest.TestCase):
    def test_ao_saucer_is_positive_long_only_and_above_ema(self) -> None:
        values = {
            "ao": 3.0,
            "previous_ao": 2.0,
            "second_previous_ao": 4.0,
            "trend": 1,
            "close": 101.0,
            "ema": 100.0,
        }
        self.assertTrue(ao_saucer_signal(**values))
        self.assertFalse(ao_saucer_signal(**(values | {"trend": -1})))
        self.assertFalse(ao_saucer_signal(**(values | {"close": 100.0})))
        self.assertFalse(ao_saucer_signal(**(values | {"ao": -1.0})))

    def test_fractal_breakout_sets_long_then_reversal_closes_all(self) -> None:
        state = SourceState(ema_length=3, max_layers=5)
        state.up_activation = 105.0
        state.previous_up_activation = 105.0
        state.previous_high = 104.0
        decision = state.update(high=106.0, low=103.0, close=105.0)
        self.assertEqual(state.trend, 1)
        self.assertFalse(decision.close_all)

        state.down_activation = 99.0
        state.previous_down_activation = 99.0
        state.previous_low = 100.0
        decision = state.update(high=101.0, low=98.0, close=99.0)
        self.assertEqual(state.trend, -1)
        self.assertTrue(decision.close_all)
        self.assertEqual(decision.signal_number, 0)

    def test_source_never_exposes_an_entry_after_the_fifth_layer(self) -> None:
        state = SourceState(ema_length=3, max_layers=5)
        state.signals_in_row = 5
        state.saucer_activation = 100.0
        state.previous_saucer_signal = False
        state.ao_history.extend([4.0, 2.0])
        state.trend = 1
        state.ema.value = 90.0
        state.ema._seed.clear()
        state.ao_fast.value = 3.0
        state.ao_slow.value = 0.0
        state.ao_fast._values.extend([3.0] * 5)
        state.ao_slow._values.extend([0.0] * 34)
        decision = state.update(high=101.0, low=99.0, close=100.0)
        self.assertEqual(decision.signal_number, 6)
        self.assertIsNone(decision.entry_activation)


if __name__ == "__main__":
    unittest.main()
