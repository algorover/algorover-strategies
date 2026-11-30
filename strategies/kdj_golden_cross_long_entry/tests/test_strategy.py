from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.kdj_golden_cross_long_entry.strategy import KdjGoldenCrossLongEntry
from strategies.kdj_golden_cross_long_entry.strategy import KdjGoldenCrossLongEntryConfig
from strategies.kdj_golden_cross_long_entry.strategy import _KdjState


class PackageTests(unittest.TestCase):
    def test_config_preserves_source_defaults(self):
        config = KdjGoldenCrossLongEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = KdjGoldenCrossLongEntry(config)

        self.assertEqual(config.period, 9)
        self.assertEqual(config.signal, 3)
        self.assertEqual(config.profit_margin, 1.2)
        self.assertEqual(config.stop_loss_margin, 0.98)
        self.assertIsNotNone(strategy)

    def test_bcwsma_uses_zero_for_first_recursive_value(self):
        state = _KdjState(period=2, signal=3)

        self.assertIsNone(state.update(10.0, 0.0, 5.0))
        values = state.update(20.0, 0.0, 10.0)

        self.assertIsNotNone(values)
        k, d, j = values
        self.assertAlmostEqual(k, 100.0 / 6.0)
        self.assertAlmostEqual(d, 100.0 / 18.0)
        self.assertAlmostEqual(j, 3.0 * k - 2.0 * d)

    def test_reset_clears_recursive_and_window_state(self):
        state = _KdjState(period=2, signal=3)
        state.update(10.0, 0.0, 5.0)
        state.update(20.0, 0.0, 10.0)

        state.reset()

        self.assertFalse(state.initialized)
        self.assertIsNone(state.k)
        self.assertIsNone(state.d)
        self.assertIsNone(state.j)
        self.assertEqual(len(state.highs), 0)

    def test_signal_direction_is_j_crossing_above_d(self):
        self.assertTrue(KdjGoldenCrossLongEntry._is_long_entry(40.0, 39.0, 41.0, 42.0))
        self.assertFalse(KdjGoldenCrossLongEntry._is_long_entry(39.0, 40.0, 42.0, 41.0))

    def test_exit_requires_j_strictly_above_100(self):
        self.assertFalse(KdjGoldenCrossLongEntry._is_exit(100.0))
        self.assertTrue(KdjGoldenCrossLongEntry._is_exit(100.0001))

    def test_flat_range_invalidates_recursive_values(self):
        state = _KdjState(period=2, signal=3)
        state.update(10.0, 0.0, 5.0)
        state.update(20.0, 0.0, 10.0)

        state.update(7.0, 7.0, 7.0)
        values = state.update(7.0, 7.0, 7.0)

        self.assertIsNone(values)
        self.assertIsNone(state.k)
        self.assertIsNone(state.d)
        self.assertIsNone(state.j)


if __name__ == "__main__":
    unittest.main()
