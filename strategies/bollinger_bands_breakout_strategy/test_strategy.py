import inspect
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.bollinger_bands_breakout_strategy as package
from strategies.bollinger_bands_breakout_strategy.strategy import BollingerBandsBreakoutStrategy
from strategies.bollinger_bands_breakout_strategy.strategy import BollingerBandsBreakoutStrategyConfig


class BollingerBandsBreakoutPackageTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_breakout_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_breakout_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandsBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandsBreakoutStrategy])
        self.assertEqual(
            package.__all__,
            ["BollingerBandsBreakoutStrategy", "BollingerBandsBreakoutStrategyConfig"],
        )

    def test_entry_breakouts_choose_source_direction(self) -> None:
        target = BollingerBandsBreakoutStrategy._target_direction

        self.assertEqual(
            target(
                current_direction=0,
                previous_close=100.0,
                close=111.0,
                previous_basis=100.0,
                basis=101.0,
                previous_upper=110.0,
                upper=110.5,
                previous_lower=90.0,
                lower=91.5,
            ),
            1,
        )
        self.assertEqual(
            target(
                current_direction=0,
                previous_close=100.0,
                close=89.0,
                previous_basis=100.0,
                basis=99.0,
                previous_upper=110.0,
                upper=109.0,
                previous_lower=90.0,
                lower=89.5,
            ),
            -1,
        )

    def test_basis_crossovers_exit_matching_positions(self) -> None:
        target = BollingerBandsBreakoutStrategy._target_direction
        common = {
            "previous_close": 102.0,
            "close": 99.0,
            "previous_basis": 100.0,
            "basis": 100.0,
            "previous_upper": 110.0,
            "upper": 110.0,
            "previous_lower": 90.0,
            "lower": 90.0,
        }

        self.assertEqual(target(current_direction=1, **common), 0)
        self.assertEqual(target(current_direction=-1, **common), -1)


if __name__ == "__main__":
    unittest.main()
