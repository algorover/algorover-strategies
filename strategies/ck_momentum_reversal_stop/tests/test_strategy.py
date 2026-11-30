import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ck_momentum_reversal_stop import CkMomentumReversalStop
from strategies.ck_momentum_reversal_stop import CkMomentumReversalStopConfig
from strategies.ck_momentum_reversal_stop.strategy import _CkSignalTracker


class CkSignalTrackerTests(unittest.TestCase):
    def _tracker(self, reverse_signals: bool = False) -> _CkSignalTracker:
        return _CkSignalTracker(
            hi_period=1,
            hi_smoothing=1,
            lo_period=1,
            lo_smoothing=1,
            hi_multiplier=1.0,
            lo_multiplier=1.0,
            reverse_signals=reverse_signals,
        )

    def test_emits_only_state_reversals(self):
        tracker = self._tracker()
        self.assertEqual(tracker.update(10.0, 1.0, 1.0), (False, False))
        self.assertEqual(tracker.update(9.0, 1.0, 1.0), (False, False))
        self.assertEqual(tracker.update(8.0, 1.0, 1.0), (False, False))
        self.assertEqual(tracker.update(9.0, 1.0, 1.0), (True, False))
        self.assertEqual(tracker.update(10.0, 1.0, 1.0), (False, False))
        self.assertEqual(tracker.update(9.0, 1.0, 1.0), (False, True))

    def test_reverse_option_swaps_executable_sides(self):
        tracker = self._tracker(reverse_signals=True)
        tracker.update(10.0, 1.0, 1.0)
        tracker.update(9.0, 1.0, 1.0)
        self.assertEqual(tracker.update(10.0, 1.0, 1.0), (False, True))
        self.assertEqual(tracker.update(9.0, 1.0, 1.0), (True, False))

    def test_source_low_stop_uses_high_prices(self):
        tracker = _CkSignalTracker(1, 1, 2, 1, 1.0, 1.0, False)
        tracker.update(10.0, 1.0, 1.0)
        self.assertEqual(list(tracker._highs_for_lo), [10.0])


class PackageTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = CkMomentumReversalStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CkMomentumReversalStop(config)
        self.assertEqual(strategy.config.hi_period, 9)
        self.assertEqual(strategy.config.hi_smoothing, 7)
        self.assertEqual(strategy.config.lo_period, 9)
        self.assertEqual(strategy.config.lo_smoothing, 5)
        self.assertEqual(strategy.config.order_fraction, 0.30)
        self.assertFalse(strategy.config.reverse_signals)

    def test_package_exports_exactly_config_and_strategy(self):
        import strategies.ck_momentum_reversal_stop as package

        self.assertEqual(
            package.__all__,
            ["CkMomentumReversalStop", "CkMomentumReversalStopConfig"],
        )


if __name__ == "__main__":
    unittest.main()
