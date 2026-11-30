from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.heiken_ashi_supertrend_combination import HeikenAshiSupertrendCombinationStrategy
from strategies.heiken_ashi_supertrend_combination import HeikenAshiSupertrendCombinationStrategyConfig
from strategies.heiken_ashi_supertrend_combination.strategy import HeikinAshiState
from strategies.heiken_ashi_supertrend_combination.strategy import HeikinAshiSupertrendState
from strategies.heiken_ashi_supertrend_combination.strategy import take_profit_price


class HeikenAshiSupertrendCombinationRulesTest(unittest.TestCase):
    def test_heikin_ashi_uses_recursive_open_and_source_extremes(self) -> None:
        state = HeikinAshiState()
        first = state.update(10.0, 14.0, 8.0, 12.0)
        second = state.update(12.0, 16.0, 11.0, 15.0)

        self.assertEqual(first.open, 11.0)
        self.assertEqual(first.close, 11.0)
        self.assertEqual((first.high, first.low), (14.0, 8.0))
        self.assertEqual(second.open, 11.0)
        self.assertEqual(second.close, 13.5)
        self.assertEqual((second.high, second.low), (16.0, 11.0))

    def test_supertrend_waits_for_full_pine_rma_seed(self) -> None:
        state = HeikinAshiSupertrendState(atr_period=3, factor=2.0)

        self.assertEqual(state.update(11.0, 9.0, 10.0), (None, None, None))
        self.assertEqual(state.update(12.0, 10.0, 11.0), (None, None, None))
        line, direction, signal = state.update(13.0, 11.0, 12.0)

        self.assertEqual(line, 16.0)
        self.assertEqual(direction, 1)
        self.assertIsNone(signal)

    def test_supertrend_flip_direction_matches_source_entries(self) -> None:
        state = HeikinAshiSupertrendState(atr_period=1, factor=1.0)

        self.assertEqual(state.update(11.0, 9.0, 10.0)[1:], (1, None))
        self.assertEqual(state.update(14.0, 12.0, 14.0)[1:], (-1, "LONG"))
        self.assertEqual(state.update(9.0, 7.0, 7.0)[1:], (1, "SHORT"))

    def test_take_profit_uses_previous_source_close_as_distance(self) -> None:
        self.assertAlmostEqual(take_profit_price(102.0, 100.0, 1.1, "LONG"), 103.1)
        self.assertAlmostEqual(take_profit_price(98.0, 100.0, 1.1, "SHORT"), 96.9)
        with self.assertRaisesRegex(ValueError, "Unsupported side"):
            take_profit_price(100.0, 100.0, 1.1, "FLAT")

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.heiken_ashi_supertrend_combination as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [value for value in exported if isinstance(value, type) and issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if isinstance(value, type) and issubclass(value, Strategy)]

        self.assertEqual(configs, [HeikenAshiSupertrendCombinationStrategyConfig])
        self.assertEqual(strategies, [HeikenAshiSupertrendCombinationStrategy])


if __name__ == "__main__":
    unittest.main()
