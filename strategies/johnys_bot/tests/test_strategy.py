from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.johnys_bot as strategy_package
from strategies.johnys_bot.strategy import MasanakamuraAdx
from strategies.johnys_bot.strategy import VolumeRsi
from strategies.johnys_bot.strategy import bracket_exit_reason
from strategies.johnys_bot.strategy import combine_source_conditions


class SourceIndicatorTest(unittest.TestCase):
    def test_default_adx_preserves_direction(self) -> None:
        indicator = MasanakamuraAdx(13)
        for index in range(20):
            close = 100.0 + index
            indicator.update(close + 1.0, close - 1.0, close)
        self.assertIsNotNone(indicator.value)
        self.assertGreater(indicator.plus or 0.0, indicator.minus or 0.0)
        self.assertGreater(indicator.value or 0.0, 15.0)

    def test_volume_rsi_uses_price_change_times_volume(self) -> None:
        indicator = VolumeRsi(25)
        indicator.update(100.0, 10.0)
        indicator.update(102.0, 5.0)
        self.assertEqual(indicator.value, 100.0)
        indicator.update(101.0, 20.0)
        self.assertLess(indicator.value or 100.0, 52.0)


class BracketLifecycleTest(unittest.TestCase):
    def test_long_take_profit_and_stop_loss_keep_source_percentages(self) -> None:
        self.assertEqual(bracket_exit_reason(1, 100.0, 100.0, 101.5, 99.0, 0.015, 0.072), "take_profit")
        self.assertEqual(bracket_exit_reason(1, 100.0, 100.0, 101.0, 92.8, 0.015, 0.072), "stop_loss")

    def test_short_take_profit_and_stop_loss_keep_source_percentages(self) -> None:
        self.assertEqual(bracket_exit_reason(-1, 100.0, 100.0, 101.0, 98.5, 0.015, 0.072), "take_profit")
        self.assertEqual(bracket_exit_reason(-1, 100.0, 100.0, 107.2, 99.0, 0.015, 0.072), "stop_loss")

    def test_intrabar_path_resolves_a_bar_touching_both_levels(self) -> None:
        self.assertEqual(bracket_exit_reason(1, 100.0, 101.0, 108.0, 92.0, 0.015, 0.072), "take_profit")
        self.assertEqual(bracket_exit_reason(1, 100.0, 99.0, 108.0, 92.0, 0.015, 0.072), "stop_loss")


class SourceDirectionTest(unittest.TestCase):
    def test_each_long_branch_keeps_long_direction(self) -> None:
        for branch in ("long_basic", "long_bollinger", "long_reversal"):
            values = {
                "long_basic": False,
                "short_basic": False,
                "long_bollinger": False,
                "short_bollinger": False,
                "long_reversal": False,
                "short_reversal": False,
            }
            values[branch] = True
            self.assertEqual(combine_source_conditions(**values), 1)

    def test_each_short_branch_keeps_short_direction(self) -> None:
        for branch in ("short_basic", "short_bollinger", "short_reversal"):
            values = {
                "long_basic": False,
                "short_basic": False,
                "long_bollinger": False,
                "short_bollinger": False,
                "long_reversal": False,
                "short_reversal": False,
            }
            values[branch] = True
            self.assertEqual(combine_source_conditions(**values), -1)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_default_config_and_marketplace_keep_assigned_contract(self) -> None:
        package = Path(__file__).parents[1]
        default = json.loads((package / "configs" / "default.json").read_text())
        marketplace = json.loads((package / "marketplace.json").read_text())
        self.assertEqual(default["strategy"]["bar_type"], "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.assertEqual(default["strategy"]["take_profit"], 0.015)
        self.assertEqual(default["strategy"]["stop_loss"], 0.072)
        self.assertEqual(marketplace["slug"], "johnys-bot")


if __name__ == "__main__":
    unittest.main()
