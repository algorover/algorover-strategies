from __future__ import annotations

from pathlib import Path

import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from strategies import alpha_beast
from strategies.alpha_beast.strategy import AlphaBeastConfig
from strategies.alpha_beast.strategy import AlphaBeastSignalState
from strategies.alpha_beast.strategy import AtrState
from strategies.alpha_beast.strategy import RsiState


class AlphaBeastRulesTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(alpha_beast, name) for name in alpha_beast.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(alpha_beast.__all__, ["AlphaBeast", "AlphaBeastConfig"])
        self.assertEqual(configs, [alpha_beast.AlphaBeastConfig])
        self.assertEqual(strategies, [alpha_beast.AlphaBeast])

    def test_discovery_resolves_local_package(self) -> None:
        resolved = resolve_strategy("alpha_beast", strategies_root=Path(__file__).parents[2])
        self.assertIs(resolved.strategy_cls, alpha_beast.AlphaBeast)
        self.assertIs(resolved.config_cls, AlphaBeastConfig)

    def test_rsi_uses_wilder_seed_and_update(self) -> None:
        rsi = RsiState(3)
        self.assertIsNone(rsi.update(10.0))
        self.assertIsNone(rsi.update(11.0))
        self.assertIsNone(rsi.update(10.0))
        self.assertAlmostEqual(rsi.update(12.0), 75.0)
        self.assertAlmostEqual(rsi.update(11.0), 54.54545454545455)

    def test_atr_uses_true_range_and_wilder_update(self) -> None:
        atr = AtrState(2)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertEqual(atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertEqual(atr.update(13.0, 12.0, 12.5), 1.75)

    def test_signal_preserves_direction_compared_with_close(self) -> None:
        state = AlphaBeastSignalState(
            rsi_length=1,
            rsi_threshold=60,
            atr_length=1,
            supertrend_factor=3.0,
            supertrend_length=1,
            volume_sma_length=1,
            volume_multiplier=0.5,
        )
        state.update(high=10.0, low=9.0, close=9.5, volume=10.0)
        signal = state.update(high=12.0, low=10.0, close=11.0, volume=20.0)
        self.assertEqual(signal.direction, 1)
        self.assertTrue(signal.long)
        self.assertFalse(signal.short)

    def test_short_threshold_is_symmetric_around_fifty(self) -> None:
        state = AlphaBeastSignalState(
            rsi_length=1,
            rsi_threshold=60,
            atr_length=1,
            supertrend_factor=3.0,
            supertrend_length=1,
            volume_sma_length=1,
            volume_multiplier=0.5,
        )
        state.update(high=0.9, low=0.7, close=0.8, volume=10.0)
        signal = state.update(high=0.8, low=0.5, close=0.6, volume=20.0)
        self.assertEqual(signal.rsi, 0.0)
        self.assertTrue(signal.short)
        self.assertFalse(signal.long)


if __name__ == "__main__":
    unittest.main()
