from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.triple_ema_crossover_dynamic_exits as package
from strategies.triple_ema_crossover_dynamic_exits.strategy import Signal
from strategies.triple_ema_crossover_dynamic_exits.strategy import TripleEmaCrossoverDynamicExits
from strategies.triple_ema_crossover_dynamic_exits.strategy import TripleEmaCrossoverDynamicExitsConfig
from strategies.triple_ema_crossover_dynamic_exits.strategy import crossover_signal
from strategies.triple_ema_crossover_dynamic_exits.strategy import long_exit_prices


class TripleEmaCrossoverDynamicExitsTest(unittest.TestCase):
    def test_source_defaults_construct_config_explicitly(self) -> None:
        config = TripleEmaCrossoverDynamicExitsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.short_ema_period, 9)
        self.assertEqual(config.medium_ema_period, 15)
        self.assertEqual(config.long_ema_period, 50)
        self.assertEqual(config.stop_loss_points, 100)
        self.assertEqual(config.take_profit_points, 200)

    def test_long_entry_requires_bullish_cross_and_long_filter(self) -> None:
        self.assertIs(crossover_signal(9.0, 10.0, 11.0, 10.0, 101.0, 100.0), Signal.ENTER_LONG)
        self.assertIsNone(crossover_signal(9.0, 10.0, 11.0, 10.0, 99.0, 100.0))

    def test_long_exit_requires_bearish_cross_and_long_filter(self) -> None:
        self.assertIs(crossover_signal(11.0, 10.0, 9.0, 10.0, 99.0, 100.0), Signal.EXIT_LONG)
        self.assertIsNone(crossover_signal(11.0, 10.0, 9.0, 10.0, 101.0, 100.0))

    def test_equal_previous_values_count_as_crossovers(self) -> None:
        self.assertIs(crossover_signal(10.0, 10.0, 11.0, 10.0, 101.0, 100.0), Signal.ENTER_LONG)
        self.assertIs(crossover_signal(10.0, 10.0, 9.0, 10.0, 99.0, 100.0), Signal.EXIT_LONG)

    def test_exit_prices_use_pine_tick_distances(self) -> None:
        self.assertEqual(long_exit_prices(100.0, 0.01, 100, 200), (99.0, 102.0))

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
        self.assertEqual(concrete_configs, [TripleEmaCrossoverDynamicExitsConfig])
        self.assertEqual(concrete_strategies, [TripleEmaCrossoverDynamicExits])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        strategy = default["strategy"]
        market = default["backtest"]["markets"][0]
        TripleEmaCrossoverDynamicExitsConfig(**strategy)
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["short_ema_period"], strategy["medium_ema_period"])
        self.assertLess(strategy["medium_ema_period"], strategy["long_ema_period"])
        self.assertTrue(marketplace["version"])


if __name__ == "__main__":
    unittest.main()
