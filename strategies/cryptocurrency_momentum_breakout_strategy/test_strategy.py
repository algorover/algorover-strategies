from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.cryptocurrency_momentum_breakout_strategy as package
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import BodySignal
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import CryptocurrencyMomentumBreakout
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import CryptocurrencyMomentumBreakoutConfig
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import RollingBodyAverage
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import body_signal
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import entry_stops
from strategies.cryptocurrency_momentum_breakout_strategy.strategy import exit_required


class CryptocurrencyMomentumBreakoutTest(unittest.TestCase):
    def test_rolling_average_uses_only_the_configured_window(self) -> None:
        average = RollingBodyAverage(3)
        average.update(1.0)
        average.update(2.0)
        self.assertFalse(average.initialized)
        average.update(3.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)
        average.update(7.0)
        self.assertEqual(average.value, 4.0)

    def test_signal_preserves_strict_body_and_direction_conditions(self) -> None:
        self.assertIs(body_signal(100.0, 107.0, 2.0, 3.0), BodySignal.PUMP)
        self.assertIs(body_signal(107.0, 100.0, 2.0, 3.0), BodySignal.DUMP)
        self.assertIsNone(body_signal(100.0, 106.0, 2.0, 3.0))
        self.assertIsNone(body_signal(100.0, 100.0, 0.0, 3.0))

    def test_entry_stops_preserve_source_defaults(self) -> None:
        self.assertEqual(entry_stops(95.0, 100.0, 100.0), (95.0, 0.0))
        self.assertEqual(entry_stops(95.0, 100.0, 5.0), (95.0, 95.0))

    def test_exit_uses_dump_or_strict_low_breach(self) -> None:
        self.assertTrue(exit_required(BodySignal.DUMP, 100.0, 95.0, 90.0))
        self.assertTrue(exit_required(None, 94.9, 95.0, 90.0))
        self.assertTrue(exit_required(None, 89.9, 85.0, 90.0))
        self.assertFalse(exit_required(None, 95.0, 95.0, 90.0))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [CryptocurrencyMomentumBreakoutConfig])
        self.assertEqual(concrete_strategies, [CryptocurrencyMomentumBreakout])

    def test_metadata_preserves_current_preset_contract(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        self.assertEqual(default["strategy"]["multiplier"], 3.0)
        self.assertEqual(default["strategy"]["length"], 50)
        self.assertEqual(default["strategy"]["stop_loss_pct"], 100.0)
        self.assertEqual(
            default["strategy"]["bar_type"],
            "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(marketplace["version"], "0.1.1")


if __name__ == "__main__":
    unittest.main()
