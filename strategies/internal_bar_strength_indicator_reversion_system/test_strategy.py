import inspect
import unittest

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

import strategies.internal_bar_strength_indicator_reversion_system as strategy_package
from strategies.internal_bar_strength_indicator_reversion_system.strategy import _protective_prices
from strategies.internal_bar_strength_indicator_reversion_system.strategy import _signal_for_bar


class InternalBarStrengthIndicatorReversionSystemTest(unittest.TestCase):
    def test_signal_preserves_source_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(_signal_for_bar(100.0, 0.0, 4.0, 5.0, 99.0), OrderSide.BUY)
        self.assertEqual(_signal_for_bar(100.0, 0.0, 100.0, 5.0, 99.0), OrderSide.SELL)
        self.assertIsNone(_signal_for_bar(100.0, 0.0, 5.0, 5.0, 99.0))
        self.assertIsNone(_signal_for_bar(100.0, 0.0, 99.0, 5.0, 99.0))

    def test_zero_range_bar_has_no_signal(self) -> None:
        self.assertIsNone(_signal_for_bar(10.0, 10.0, 10.0, 5.0, 99.0))

    def test_protective_prices_use_source_tick_counts(self) -> None:
        self.assertEqual(_protective_prices(100.0, 0.5, OrderSide.BUY, 10, 2), (105.0, 99.0))
        self.assertEqual(_protective_prices(100.0, 0.5, OrderSide.SELL, 10, 2), (95.0, 101.0))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(strategy_package).values()
            if inspect.isclass(value)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(strategy_package).values()
            if inspect.isclass(value)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(len(concrete_configs), 1)
        self.assertEqual(len(concrete_strategies), 1)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("internal_bar_strength_indicator_reversion_system", strategies_root=Path(__file__).resolve().parents[1])

        self.assertIs(
            descriptor.strategy_cls,
            strategy_package.InternalBarStrengthIndicatorReversionSystem,
        )
        self.assertIs(
            descriptor.config_cls,
            strategy_package.InternalBarStrengthIndicatorReversionSystemConfig,
        )


if __name__ == "__main__":
    unittest.main()
