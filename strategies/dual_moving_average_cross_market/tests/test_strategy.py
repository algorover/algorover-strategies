from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_moving_average_cross_market as package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_cross_market.strategy import DualMovingAverageCrossMarket
from strategies.dual_moving_average_cross_market.strategy import DualMovingAverageCrossMarketConfig
from strategies.dual_moving_average_cross_market.strategy import HullMovingAverage
from strategies.dual_moving_average_cross_market.strategy import PineWma
from strategies.dual_moving_average_cross_market.strategy import T3MovingAverage
from strategies.dual_moving_average_cross_market.strategy import calculate_exit_levels
from strategies.dual_moving_average_cross_market.strategy import evaluate_direction
from strategies.dual_moving_average_cross_market.strategy import exit_level_touched


class DualMovingAverageCrossMarketTests(unittest.TestCase):
    def test_config_uses_fmz_source_defaults(self):
        config = DualMovingAverageCrossMarketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.length_ma, 50)
        self.assertEqual(config.t3_volume_factor, 0.7)
        self.assertEqual(config.long_take_profit, 0.08)
        self.assertEqual(config.long_stop_loss, 1.0)
        self.assertEqual(config.short_take_profit, 0.03)
        self.assertEqual(config.short_stop_loss, 0.06)
        self.assertIsNotNone(DualMovingAverageCrossMarket(config))

    def test_weighted_average_uses_linear_weights(self):
        average = PineWma(period=3)

        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertAlmostEqual(average.update(3.0), 14.0 / 6.0)
        self.assertAlmostEqual(average.update(4.0), 20.0 / 6.0)

    def test_hull_average_waits_for_all_nested_windows(self):
        average = HullMovingAverage(period=4)
        outputs = [average.update(value) for value in (1.0, 2.0, 3.0, 4.0)]

        self.assertEqual(outputs, [None, None, None, None])
        self.assertAlmostEqual(average.update(5.0), 5.0)

    def test_t3_cascade_seeds_from_first_close(self):
        average = T3MovingAverage(period=50, volume_factor=0.7)

        self.assertAlmostEqual(average.update(100.0), 100.0)
        second = average.update(110.0)
        self.assertGreater(second, 100.0)
        self.assertLess(second, 110.0)

    def test_direction_preserves_strict_source_comparisons(self):
        rising = evaluate_direction(101.0, 100.0)
        falling = evaluate_direction(99.0, 100.0)
        flat = evaluate_direction(100.0, 100.0)

        self.assertTrue(rising.long_entry)
        self.assertFalse(rising.short_entry)
        self.assertTrue(falling.short_entry)
        self.assertFalse(falling.long_entry)
        self.assertFalse(flat.long_entry)
        self.assertFalse(flat.short_entry)

    def test_long_exit_levels_use_source_percentages(self):
        levels = calculate_exit_levels(
            is_long=True,
            entry_price=100.0,
            reference_close=110.0,
            take_profit_fraction=0.08,
            stop_loss_fraction=1.0,
        )

        self.assertAlmostEqual(levels.take_profit, 108.8)
        self.assertAlmostEqual(levels.stop_loss, -10.0)
        self.assertTrue(exit_level_touched(is_long=True, high=109.0, low=100.0, levels=levels))

    def test_short_exit_levels_use_source_percentages(self):
        levels = calculate_exit_levels(
            is_long=False,
            entry_price=100.0,
            reference_close=90.0,
            take_profit_fraction=0.03,
            stop_loss_fraction=0.06,
        )

        self.assertAlmostEqual(levels.take_profit, 97.3)
        self.assertAlmostEqual(levels.stop_loss, 105.4)
        self.assertTrue(exit_level_touched(is_long=False, high=106.0, low=99.0, levels=levels))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        instrument = strategy_values.pop("instrument_id")
        bar_type = strategy_values.pop("bar_type")
        config = DualMovingAverageCrossMarketConfig(
            instrument_id=InstrumentId.from_str(instrument),
            bar_type=BarType.from_str(bar_type),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]

        self.assertIsNotNone(DualMovingAverageCrossMarket(config))
        self.assertEqual(market["instrument_id"], instrument)
        self.assertEqual(market["bar_type"], bar_type)
        self.assertTrue(bar_type.startswith(f"{instrument}-"))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DualMovingAverageCrossMarketConfig])
        self.assertEqual(strategies, [DualMovingAverageCrossMarket])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy("dual_moving_average_cross_market", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
