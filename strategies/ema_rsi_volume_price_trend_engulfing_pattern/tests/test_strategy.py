from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_volume_price_trend_engulfing_pattern import (
    EmaRsiVolumePriceTrendEngulfingPatternStrategy,
)
from strategies.ema_rsi_volume_price_trend_engulfing_pattern import (
    EmaRsiVolumePriceTrendEngulfingPatternStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EmaRsiVolumePriceTrendEngulfingPatternStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = EmaRsiVolumePriceTrendEngulfingPatternStrategy(self.config)

    def test_source_defaults_are_preserved(self) -> None:
        self.assertEqual(self.config.fast_ema_period, 8)
        self.assertEqual(self.config.slow_ema_period, 20)
        self.assertEqual(self.config.divergence_period, 6)
        self.assertAlmostEqual(self.config.order_fraction, 0.639246)

    def test_bullish_divergence_is_impossible_with_nested_windows(self) -> None:
        self.strategy._lows.extend([5.0, 6.0, 4.0, 6.0, 7.0, 8.0, 9.0])
        self.strategy._highs.extend([10.0] * 7)
        self.strategy._volume_price.extend([3.0, 3.0, 2.0, 2.5, 2.6, 2.7, 2.8])
        self.assertEqual(self.strategy._divergence_flags(), (False, False))

    def test_bearish_divergence_is_impossible_with_nested_windows(self) -> None:
        self.strategy._lows.extend([5.0] * 7)
        self.strategy._highs.extend([10.0, 9.0, 11.0, 9.0, 8.0, 7.0, 6.0])
        self.strategy._volume_price.extend([1.0, 1.0, 2.0, 1.8, 1.7, 1.6, 1.5])
        self.assertEqual(self.strategy._divergence_flags(), (False, False))

    def test_engulfing_patterns_require_strict_body_engulfment(self) -> None:
        self.strategy._previous_open = 11.0
        self.strategy._previous_close = 9.0
        self.assertEqual(self.strategy._engulfing_flags(8.0, 12.0), (True, False))
        self.strategy._previous_open = 9.0
        self.strategy._previous_close = 11.0
        self.assertEqual(self.strategy._engulfing_flags(12.0, 8.0), (False, True))

    def test_equal_body_boundary_is_not_engulfing(self) -> None:
        self.strategy._previous_open = 11.0
        self.strategy._previous_close = 9.0
        self.assertEqual(self.strategy._engulfing_flags(9.0, 12.0), (False, False))

    def test_ema_cross_direction_matches_source(self) -> None:
        self.assertEqual(self.strategy._cross_flags(9.0, 10.0, 11.0, 10.0), (True, False))
        self.assertEqual(self.strategy._cross_flags(11.0, 10.0, 9.0, 10.0), (False, True))


if __name__ == "__main__":
    unittest.main()
