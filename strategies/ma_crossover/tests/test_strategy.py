import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ma_crossover import MaCrossover
from strategies.ma_crossover import MaCrossoverConfig
from strategies.ma_crossover.strategy import _cross_direction
from strategies.ma_crossover.strategy import _exit_levels
from strategies.ma_crossover.strategy import _is_before_square_off


class MaCrossoverTests(unittest.TestCase):
    def test_package_exposes_exact_strategy_classes(self):
        import strategies.ma_crossover as package

        exported = [getattr(package, name) for name in package.__all__]
        config_classes = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_classes = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(config_classes, [MaCrossoverConfig])
        self.assertEqual(strategy_classes, [MaCrossover])

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = MaCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertLess(config.fast_period, config.slow_period)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])
        self.assertTrue(str(config.bar_type).endswith("-1-HOUR-LAST-EXTERNAL"))

    def test_cross_direction_matches_pine_semantics(self):
        self.assertEqual(_cross_direction(10.0, 10.0, 11.0, 10.0), "long")
        self.assertEqual(_cross_direction(10.0, 10.0, 9.0, 10.0), "short")
        self.assertIsNone(_cross_direction(11.0, 10.0, 12.0, 10.0))
        self.assertIsNone(_cross_direction(9.0, 10.0, 8.0, 10.0))

    def test_exit_levels_preserve_fixed_price_points(self):
        self.assertEqual(_exit_levels("long", 1000.0, 100.0, 200.0), (900.0, 1200.0))
        self.assertEqual(_exit_levels("short", 1000.0, 100.0, 200.0), (1100.0, 800.0))
        self.assertEqual(_exit_levels("long", 50.0, 100.0, 200.0), (None, 250.0))
        self.assertEqual(_exit_levels("short", 50.0, 100.0, 200.0), (150.0, None))

    def test_intraday_cutoff_uses_utc_timestamp(self):
        before = int(datetime(2026, 8, 13, 15, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        after = int(datetime(2026, 8, 13, 16, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        self.assertTrue(_is_before_square_off(before, 15, 20))
        self.assertFalse(_is_before_square_off(after, 15, 20))

    def test_strategy_constructs_with_source_defaults(self):
        config = MaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MaCrossover(config)
        self.assertEqual(strategy.config.fast_period, 9)
        self.assertEqual(strategy.config.slow_period, 15)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("ma_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, MaCrossover)
        self.assertIs(descriptor.config_cls, MaCrossoverConfig)

if __name__ == "__main__":
    unittest.main()
