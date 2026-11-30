from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.keltner_breakout_long_hold.strategy import KeltnerBreakoutLongHold
from strategies.keltner_breakout_long_hold.strategy import KeltnerBreakoutLongHoldConfig


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> KeltnerBreakoutLongHold:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return KeltnerBreakoutLongHold(KeltnerBreakoutLongHoldConfig(**values))

    def test_fmz_defaults_construct(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.channel_period, 80)
        self.assertEqual(strategy.config.channel_multiplier, 3.0)
        self.assertEqual(strategy.config.volume_multiplier, 1.5)
        self.assertEqual(strategy.config.order_fraction, 0.6)
        self.assertEqual(strategy.config.entry_reference_offset, 10.0)

    def test_signal_uses_source_volume_offsets(self):
        strategy = self.make_strategy(channel_period=2, channel_multiplier=0.1)
        self.assertFalse(strategy._advance_values(10.0, 11.0, 9.0, 10.0)[0])
        self.assertFalse(strategy._advance_values(10.0, 11.0, 9.0, 10.0)[0])
        self.assertFalse(strategy._advance_values(10.0, 11.0, 9.0, 1.0)[0])
        self.assertFalse(strategy._advance_values(10.0, 11.0, 9.0, 1.0)[0])
        signal, moving_average, _ = strategy._advance_values(20.0, 20.0, 20.0, 40.0)
        self.assertTrue(signal)
        self.assertAlmostEqual(moving_average, 16.6666666667)

    def test_stop_loss_has_first_priority(self):
        strategy = self.make_strategy()
        strategy._entry_reference = 100.0
        self.assertEqual(strategy._exit_action(94.0, 200.0, 200.0), "stop_loss")

    def test_profitable_24_hour_crash_precedes_ma_branch(self):
        strategy = self.make_strategy()
        strategy._entry_reference = 100.0
        self.assertEqual(strategy._exit_action(111.0, 120.0, 124.0), "crash")

    def test_ma_exit_and_permanent_hold_match_profit_threshold(self):
        strategy = self.make_strategy()
        strategy._entry_reference = 100.0
        self.assertEqual(strategy._exit_action(105.0, 106.0, 110.0), "moving_average")
        self.assertEqual(strategy._exit_action(111.0, 112.0, 120.0), "hold_forever")
        self.assertIsNone(strategy._exit_action(111.0, 110.0, 120.0))

    def test_invalid_fraction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "stop_loss_fraction"):
            self.make_strategy(stop_loss_fraction=1.0)


if __name__ == "__main__":
    unittest.main()
