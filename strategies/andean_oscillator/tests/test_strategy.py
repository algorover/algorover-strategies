from __future__ import annotations

import math
import unittest

from nautilus_trader.model.enums import OrderSide

from strategies.andean_oscillator.strategy import AndeanEnvelope
from strategies.andean_oscillator.strategy import OscillatorValue
from strategies.andean_oscillator.strategy import signal_direction


class AndeanEnvelopeTest(unittest.TestCase):
    def test_first_bar_seeds_all_envelopes_from_close(self) -> None:
        oscillator = AndeanEnvelope(length=50, signal_length=9)

        value = oscillator.update(open_price=95.0, close_price=100.0)

        self.assertEqual(value, OscillatorValue(bull=0.0, bear=0.0, signal=0.0))
        self.assertEqual(oscillator.up1, 100.0)
        self.assertEqual(oscillator.dn1, 100.0)

    def test_second_bar_matches_original_recursive_equations(self) -> None:
        oscillator = AndeanEnvelope(length=3, signal_length=2)
        oscillator.update(open_price=100.0, close_price=100.0)

        value = oscillator.update(open_price=90.0, close_price=80.0)

        self.assertEqual(oscillator.up1, 90.0)
        self.assertEqual(oscillator.up2, 8200.0)
        self.assertEqual(oscillator.dn1, 80.0)
        self.assertEqual(oscillator.dn2, 6400.0)
        self.assertEqual(value.bull, 0.0)
        self.assertAlmostEqual(value.bear, 10.0)

    def test_reset_restores_first_bar_seeding(self) -> None:
        oscillator = AndeanEnvelope(length=50, signal_length=9)
        oscillator.update(open_price=100.0, close_price=90.0)

        oscillator.reset()
        value = oscillator.update(open_price=50.0, close_price=55.0)

        self.assertTrue(oscillator.has_value)
        self.assertEqual(value.bull, 0.0)
        self.assertEqual(value.bear, 0.0)
        self.assertFalse(math.isnan(value.signal))


class SignalDirectionTest(unittest.TestCase):
    def test_returns_long_when_bull_is_strictly_greater(self) -> None:
        value = OscillatorValue(bull=2.0, bear=1.0, signal=1.5)
        self.assertEqual(signal_direction(value), OrderSide.BUY)

    def test_returns_short_when_bear_is_strictly_greater(self) -> None:
        value = OscillatorValue(bull=1.0, bear=2.0, signal=1.5)
        self.assertEqual(signal_direction(value), OrderSide.SELL)

    def test_returns_none_when_components_are_equal(self) -> None:
        value = OscillatorValue(bull=1.0, bear=1.0, signal=1.0)
        self.assertIsNone(signal_direction(value))


if __name__ == "__main__":
    unittest.main()
