import unittest

from strategies.choppiness_channel.strategy import breakout_direction


class BreakoutDirectionTests(unittest.TestCase):
    def test_allows_only_trend_aligned_low_choppiness_breakout(self) -> None:
        self.assertEqual(
            breakout_direction(
                close=110.0,
                prior_high=108.0,
                prior_low=96.0,
                ema=104.0,
                choppiness=42.0,
                maximum_choppiness=45.0,
                allow_long=True,
                allow_short=True,
            ),
            "LONG",
        )
        self.assertIsNone(
            breakout_direction(
                close=110.0,
                prior_high=108.0,
                prior_low=96.0,
                ema=104.0,
                choppiness=48.0,
                maximum_choppiness=45.0,
                allow_long=True,
                allow_short=True,
            ),
        )

    def test_returns_short_for_downside_breakout_in_directional_regime(self) -> None:
        self.assertEqual(
            breakout_direction(
                close=92.0,
                prior_high=108.0,
                prior_low=96.0,
                ema=100.0,
                choppiness=40.0,
                maximum_choppiness=45.0,
                allow_long=True,
                allow_short=True,
            ),
            "SHORT",
        )
