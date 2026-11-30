import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.flawless_victory_dca_momentum_volatility as package
from strategies.flawless_victory_dca_momentum_volatility.strategy import (
    FlawlessVictoryDcaMomentumVolatilityStrategy,
)
from strategies.flawless_victory_dca_momentum_volatility.strategy import (
    FlawlessVictoryDcaMomentumVolatilityStrategyConfig,
)


class FlawlessVictoryDcaMomentumVolatilityPackageTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.flawless_victory_dca_momentum_volatility"
            )
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith(
                "strategies.flawless_victory_dca_momentum_volatility"
            )
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(
            concrete_configs,
            [FlawlessVictoryDcaMomentumVolatilityStrategyConfig],
        )
        self.assertEqual(
            concrete_strategies,
            [FlawlessVictoryDcaMomentumVolatilityStrategy],
        )
        self.assertEqual(
            package.__all__,
            [
                "FlawlessVictoryDcaMomentumVolatilityStrategy",
                "FlawlessVictoryDcaMomentumVolatilityStrategyConfig",
            ],
        )

    def test_signals_preserve_strict_source_direction(self) -> None:
        signals = FlawlessVictoryDcaMomentumVolatilityStrategy._signals

        self.assertEqual(
            signals(
                close=89.0,
                lower=90.0,
                upper=110.0,
                rsi=42.1,
                rsi_lower_level=42.0,
                rsi_upper_level=70.0,
            ),
            (True, False),
        )
        self.assertEqual(
            signals(
                close=111.0,
                lower=90.0,
                upper=110.0,
                rsi=70.1,
                rsi_lower_level=42.0,
                rsi_upper_level=70.0,
            ),
            (False, True),
        )
        self.assertEqual(
            signals(
                close=90.0,
                lower=90.0,
                upper=110.0,
                rsi=42.0,
                rsi_lower_level=42.0,
                rsi_upper_level=70.0,
            ),
            (False, False),
        )

    def test_rsi_value_preserves_pine_zero_boundaries(self) -> None:
        value = FlawlessVictoryDcaMomentumVolatilityStrategy._rsi_value

        self.assertEqual(value(1.0, 0.0), 100.0)
        self.assertEqual(value(0.0, 1.0), 0.0)
        self.assertEqual(value(0.0, 0.0), 100.0)
        self.assertEqual(value(1.0, 1.0), 50.0)

    def test_dca_slot_uses_utc_hour_modulo(self) -> None:
        slot = FlawlessVictoryDcaMomentumVolatilityStrategy._is_dca_slot
        timestamp = 3 * 60 * 60 * 1_000_000_000

        self.assertTrue(slot(timestamp, 3))
        self.assertFalse(slot(timestamp, 2))

    def test_exit_levels_use_average_entry_price(self) -> None:
        self.assertEqual(
            FlawlessVictoryDcaMomentumVolatilityStrategy._exit_levels(
                100.0,
                6.604,
                2.328,
            ),
            (93.396, 102.328),
        )

    def test_recommended_preset_and_marketplace_contract(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())

        self.assertEqual(
            default["strategy"]["instrument_id"],
            default["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            default["strategy"]["bar_type"],
            default["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(default["backtest"]["days"], 90)
        self.assertTrue(marketplace["version"])


if __name__ == "__main__":
    unittest.main()
