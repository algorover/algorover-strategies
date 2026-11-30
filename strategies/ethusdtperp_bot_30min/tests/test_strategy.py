from __future__ import annotations

import unittest

from strategies.ethusdtperp_bot_30min.strategy import MasanakamuraAdx
from strategies.ethusdtperp_bot_30min.strategy import PineRsi
from strategies.ethusdtperp_bot_30min.strategy import exit_levels
from strategies.ethusdtperp_bot_30min.strategy import exit_touched
from strategies.ethusdtperp_bot_30min.strategy import source_signal


class SourceSignalTest(unittest.TestCase):
    def test_long_and_short_keep_source_direction(self) -> None:
        common = {
            "adx": 20.0,
            "adx_threshold": 13.5,
            "volume": 121.0,
            "volume_average": 100.0,
            "relative_volume_trigger": 1.2,
        }
        self.assertEqual(source_signal(plus_di=30.0, minus_di=10.0, rsi=69.0, momentum=5.1, macd_signal=0.1, **common), 1)
        self.assertEqual(source_signal(plus_di=10.0, minus_di=30.0, rsi=31.0, momentum=-5.1, macd_signal=-0.1, **common), -1)

    def test_strict_boundaries_do_not_trigger(self) -> None:
        self.assertEqual(
            source_signal(
                plus_di=30.0,
                minus_di=10.0,
                adx=13.5,
                adx_threshold=13.5,
                rsi=69.0,
                volume=120.0,
                volume_average=100.0,
                relative_volume_trigger=1.2,
                momentum=5.0,
                macd_signal=0.0,
            ),
            0,
        )


class SourceIndicatorTest(unittest.TestCase):
    def test_rsi_uses_wilder_seed_and_source_scale(self) -> None:
        indicator = PineRsi(3)
        for value in (1.0, 2.0, 3.0):
            self.assertIsNone(indicator.update(value))
        self.assertEqual(indicator.update(4.0), 100.0)

    def test_masanakamura_adx_requires_complete_dx_average(self) -> None:
        indicator = MasanakamuraAdx(3)
        for index in range(2):
            indicator.update(11.0 + index, 9.0 + index, 10.0 + index)
            self.assertIsNone(indicator.value)
        indicator.update(13.0, 11.0, 12.0)
        self.assertEqual(indicator.value, 100.0)


class SourceExitTest(unittest.TestCase):
    def test_percentage_levels_keep_long_and_short_orientation(self) -> None:
        self.assertEqual(exit_levels(100.0, 1, 4.3, 1.6), (95.7, 101.6))
        self.assertEqual(exit_levels(100.0, -1, 4.3, 1.6), (104.3, 98.4))

    def test_completed_bar_touches_either_exit(self) -> None:
        self.assertTrue(exit_touched(102.0, 99.0, 95.7, 101.6, 1))
        self.assertTrue(exit_touched(101.0, 98.0, 104.3, 98.4, -1))
        self.assertFalse(exit_touched(101.0, 99.0, 95.7, 101.6, 1))


if __name__ == "__main__":
    unittest.main()
