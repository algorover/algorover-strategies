from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.kdj_trending_signals_ma.strategy import KdjTrendingSignalsMa
from strategies.kdj_trending_signals_ma.strategy import KdjTrendingSignalsMaConfig


class KdjTrendingSignalsMaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = KdjTrendingSignalsMaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
        )
        self.strategy = KdjTrendingSignalsMa(self.config)

    def test_defaults_match_source(self) -> None:
        self.assertEqual(self.config.kdj_length, 9)
        self.assertEqual(self.config.kdj_signal, 3)
        self.assertEqual(self.config.kdj_overbought, 80.0)
        self.assertEqual(self.config.kdj_oversold, 20.0)
        self.assertEqual(self.config.long_margin, 2.0)
        self.assertEqual(self.config.short_margin, 2.0)
        self.assertEqual(self.config.ma_length, 20)
        self.assertEqual(self.strategy.stoch.period_k, 9)

    def test_crossover_uses_strict_current_and_inclusive_previous_values(self) -> None:
        self.assertEqual(
            self.strategy._crosses(100.0, 100.0, 101.0, 100.5),
            (True, False),
        )
        self.assertEqual(
            self.strategy._crosses(100.0, 100.0, 99.0, 99.5),
            (False, True),
        )
        self.assertEqual(
            self.strategy._crosses(99.0, 100.0, 100.0, 100.0),
            (False, False),
        )

    def test_thresholds_are_inclusive_and_require_matching_cross(self) -> None:
        self.assertEqual(
            self.strategy._actions_for_state(20.0, True, False, False, False),
            (False, False, True, False),
        )
        self.assertEqual(
            self.strategy._actions_for_state(80.0, False, True, False, False),
            (False, False, False, True),
        )
        self.assertEqual(
            self.strategy._actions_for_state(19.0, False, False, False, False),
            (False, False, False, False),
        )

    def test_opposite_signal_reverses_existing_position(self) -> None:
        self.assertEqual(
            self.strategy._actions_for_state(80.0, False, True, True, False),
            (True, False, False, True),
        )
        self.assertEqual(
            self.strategy._actions_for_state(20.0, True, False, False, True),
            (False, True, True, False),
        )

    def test_same_direction_signal_does_not_add_to_position(self) -> None:
        self.assertEqual(
            self.strategy._actions_for_state(20.0, True, False, True, False),
            (False, False, False, False),
        )
        self.assertEqual(
            self.strategy._actions_for_state(80.0, False, True, False, True),
            (False, False, False, False),
        )


if __name__ == "__main__":
    unittest.main()
