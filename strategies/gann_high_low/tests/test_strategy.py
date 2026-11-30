from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.gann_high_low as package
from strategies.gann_high_low.strategy import GannHighLow
from strategies.gann_high_low.strategy import GannHighLowConfig
from strategies.gann_high_low.strategy import _PineSma
from strategies.gann_high_low.strategy import _SignalState
from strategies.gann_high_low.strategy import crossed_over
from strategies.gann_high_low.strategy import crossed_under


class GannHighLowTests(unittest.TestCase):
    def test_config_uses_fmz_defaults(self):
        config = GannHighLowConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )

        strategy = GannHighLow(config)

        self.assertEqual(config.high_period, 13)
        self.assertEqual(config.low_period, 21)
        self.assertEqual(config.warmup_days, 4)
        self.assertIsNotNone(strategy)

    def test_pine_sma_waits_for_a_complete_window(self):
        sma = _PineSma(3)

        self.assertIsNone(sma.update(1.0))
        self.assertIsNone(sma.update(2.0))
        self.assertEqual(sma.update(3.0), 2.0)
        self.assertEqual(sma.update(6.0), 11.0 / 3.0)

    def test_cross_helpers_preserve_strict_pine_direction(self):
        self.assertTrue(crossed_over(9.0, 11.0, 10.0, 10.0))
        self.assertTrue(crossed_under(11.0, 9.0, 10.0, 10.0))
        self.assertFalse(crossed_over(10.0, 10.0, 10.0, 10.0))
        self.assertFalse(crossed_under(10.0, 10.0, 10.0, 10.0))

    def test_signal_state_switches_to_high_sma_on_a_bearish_break(self):
        state = _SignalState(high_period=2, low_period=2)

        self.assertEqual(state.update(10.0, 8.0, 9.0), (False, False))
        self.assertEqual(state.update(12.0, 10.0, 11.0), (False, False))
        self.assertEqual(state.update(8.0, 6.0, 7.0), (False, True))
        self.assertEqual(state.direction, -1)

    def test_signal_state_switches_to_high_sma_and_can_reverse_long(self):
        state = _SignalState(high_period=2, low_period=2)

        state.update(10.0, 8.0, 9.0)
        state.update(12.0, 10.0, 11.0)
        self.assertEqual(state.update(8.0, 6.0, 7.0), (False, True))
        self.assertEqual(state.update(9.0, 7.0, 6.5), (False, False))
        self.assertEqual(state.direction, -1)
        self.assertEqual(state.update(12.0, 10.0, 11.0), (True, False))

    def test_reset_clears_delayed_series_and_direction(self):
        state = _SignalState(high_period=2, low_period=2)
        state.update(10.0, 8.0, 9.0)
        state.update(12.0, 10.0, 11.0)

        state.reset()

        self.assertIsNone(state.direction)
        self.assertEqual(state.update(10.0, 8.0, 9.0), (False, False))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [GannHighLowConfig])
        self.assertEqual(strategies, [GannHighLow])


if __name__ == "__main__":
    unittest.main()
