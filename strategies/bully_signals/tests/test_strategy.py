from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.bully_signals import BullySignalsStrategy
from strategies.bully_signals import BullySignalsStrategyConfig
from strategies.bully_signals.strategy import SourceQqe


class SourceQqeTest(unittest.TestCase):
    def test_first_rising_regime_emits_one_long_signal(self) -> None:
        indicator = SourceQqe(rsi_period=2, smoothing=1, qqe_factor=1.0)
        signals = [indicator.update(close) for close in (10.0, 9.0, 10.0, 11.0, 12.0)]
        self.assertEqual(signals.count(1), 1)
        self.assertEqual(signals[-1], 0)

    def test_reversal_preserves_long_then_short_direction(self) -> None:
        indicator = SourceQqe(rsi_period=2, smoothing=1, qqe_factor=1.0)
        signals = [
            indicator.update(close)
            for close in (10.0, 9.0, 10.0, 11.0, 12.0, 11.0, 10.0, 9.0)
        ]
        self.assertIn(1, signals)
        self.assertIn(-1, signals)
        self.assertLess(signals.index(1), signals.index(-1))

    def test_reset_clears_indicator_state(self) -> None:
        indicator = SourceQqe(rsi_period=2, smoothing=1, qqe_factor=1.0)
        for close in (10.0, 9.0, 10.0, 11.0):
            indicator.update(close)
        self.assertTrue(indicator.initialized)
        indicator.reset()
        self.assertFalse(indicator.initialized)
        self.assertEqual(indicator.update(10.0), 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.bully_signals as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [BullySignalsStrategyConfig])
        self.assertEqual(strategies, [BullySignalsStrategy])


if __name__ == "__main__":
    unittest.main()
