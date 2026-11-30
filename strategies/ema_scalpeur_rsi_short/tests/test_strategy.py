from __future__ import annotations

import math
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_scalpeur_rsi_short import EmaScalpeurRsiShortStrategy
from strategies.ema_scalpeur_rsi_short import EmaScalpeurRsiShortStrategyConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EmaScalpeurRsiShortStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = EmaScalpeurRsiShortStrategy(self.config)

    def test_source_defaults_are_preserved(self) -> None:
        self.assertEqual(self.config.entry_fast_ema_period, 9)
        self.assertEqual(self.config.entry_slow_ema_period, 26)
        self.assertEqual(self.config.exit_first_ema_period, 100)
        self.assertEqual(self.config.exit_second_ema_period, 55)
        self.assertEqual(self.config.rsi_period, 5)
        self.assertEqual(self.config.rsi_threshold, 40.0)
        self.assertEqual(self.config.warmup_days, 18)

    def test_entry_requires_crossunder_and_rsi_above_threshold(self) -> None:
        signals = [
            self.strategy._advance(
                100.0 + 0.05 * index + 2.0 * math.sin(2.0 * math.pi * index / 8.0),
            )
            for index in range(40)
        ]
        self.assertIn((True, False), signals)

    def test_low_rsi_crossunder_does_not_enter(self) -> None:
        for close in [100.0] * 30:
            self.strategy._advance(close)
        signals = [self.strategy._advance(close) for close in [90.0, 80.0, 70.0, 60.0]]
        self.assertNotIn((True, False), signals)

    def test_exit_uses_ema_100_crossover_above_ema_55(self) -> None:
        for close in [120.0] * 110:
            self.strategy._advance(close)
        signals = [self.strategy._advance(close) for close in [80.0] * 5]
        self.assertTrue(any(exit_short for _, exit_short in signals))

    def test_order_fraction_above_envelope_is_rejected(self) -> None:
        config = EmaScalpeurRsiShortStrategyConfig(
            instrument_id=self.config.instrument_id,
            bar_type=self.config.bar_type,
            order_fraction=1.01,
        )
        with self.assertRaisesRegex(ValueError, "order_fraction exceeds exposure envelope"):
            EmaScalpeurRsiShortStrategy(config)


if __name__ == "__main__":
    unittest.main()
