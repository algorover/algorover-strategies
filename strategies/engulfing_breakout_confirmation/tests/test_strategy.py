from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.engulfing_breakout_confirmation.strategy import Candle
from strategies.engulfing_breakout_confirmation.strategy import EngulfingBreakoutConfirmation
from strategies.engulfing_breakout_confirmation.strategy import EngulfingBreakoutConfirmationConfig
from strategies.engulfing_breakout_confirmation.strategy import EngulfingSignalState
from strategies.engulfing_breakout_confirmation.strategy import is_bearish_engulfing
from strategies.engulfing_breakout_confirmation.strategy import is_bullish_engulfing


class EngulfingRulesTest(unittest.TestCase):
    def test_detects_strict_bullish_and_bearish_engulfing(self) -> None:
        bearish = Candle(10.0, 10.2, 8.8, 9.0)
        bullish = Candle(8.9, 10.5, 8.7, 10.1)
        self.assertTrue(is_bullish_engulfing(bearish, bullish))
        self.assertTrue(is_bearish_engulfing(bullish, Candle(10.2, 10.3, 8.6, 8.8)))

    def test_long_requires_two_prior_bearish_levels(self) -> None:
        state = EngulfingSignalState()
        state.bear_lows.extend((9.2, 9.4))
        setup = state.evaluate(
            Candle(10.0, 10.1, 8.9, 9.0),
            Candle(8.8, 10.6, 8.7, 10.2),
            pip_offset=0.003,
        )
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup.direction, "LONG")
        self.assertAlmostEqual(setup.stop_price, 8.697)
        self.assertAlmostEqual(setup.target_price, 10.603)

    def test_one_prior_level_is_not_enough(self) -> None:
        state = EngulfingSignalState()
        state.bear_lows.append(9.2)
        setup = state.evaluate(
            Candle(10.0, 10.1, 8.9, 9.0),
            Candle(8.8, 10.6, 8.7, 10.2),
            pip_offset=0.003,
        )
        self.assertIsNone(setup)

    def test_invalid_confirmation_window_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "confirmation_count"):
            EngulfingBreakoutConfirmation(
                EngulfingBreakoutConfirmationConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
                    ),
                    history_size=2,
                    confirmation_count=3,
                )
            )


if __name__ == "__main__":
    unittest.main()
