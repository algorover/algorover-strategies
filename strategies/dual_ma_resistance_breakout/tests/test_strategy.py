from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_resistance_breakout.strategy import DualMaResistanceBreakoutConfig
from strategies.dual_ma_resistance_breakout.strategy import crossed
from strategies.dual_ma_resistance_breakout.strategy import pine_rsi
from strategies.dual_ma_resistance_breakout.strategy import should_enter_long
from strategies.dual_ma_resistance_breakout.strategy import simple_moving_average
from strategies.dual_ma_resistance_breakout.strategy import stop_loss_triggered
from strategies.dual_ma_resistance_breakout.strategy import take_profit_price


class DualMaResistanceBreakoutTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DualMaResistanceBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=20,
            medium_period=44,
            slow_period=100,
            rsi_period=14,
            volume_period=10,
            profit_target_multiplier=1.15,
            stop_loss_multiplier=0.97,
            wait_bars=10,
            ma_distance_multiplier=1.01,
            near_high_multiplier=0.993,
            rsi_threshold=50.0,
            warmup_days=5,
            initial_capital=100000.0,
            order_fraction=0.6392,
        )

        self.assertEqual(config.fast_period, 20)
        self.assertEqual(config.medium_period, 44)
        self.assertEqual(config.slow_period, 100)
        self.assertEqual(config.profit_target_multiplier, 1.15)
        self.assertEqual(config.stop_loss_multiplier, 0.97)

    def test_pure_indicators_match_source_definitions(self) -> None:
        self.assertEqual(simple_moving_average([1.0, 2.0, 3.0], 2), 2.5)
        self.assertIsNone(simple_moving_average([1.0], 2))
        self.assertEqual(pine_rsi(list(range(1, 17)), 14), 100.0)
        self.assertTrue(crossed(9.0, 10.0, 11.0, 10.0))
        self.assertTrue(crossed(11.0, 10.0, 9.0, 10.0))
        self.assertFalse(crossed(11.0, 10.0, 12.0, 10.0))

    def test_entry_preserves_breakout_and_near_high_filters(self) -> None:
        inputs = {
            "close": 105.0,
            "high": 106.0,
            "previous_high": 104.0,
            "volume": 120.0,
            "volume_average": 100.0,
            "fast_sma": 100.0,
            "medium_sma": 99.0,
            "slow_sma": 98.0,
            "rsi": 55.0,
            "ma_cross": False,
            "bars_since_sell": 11,
            "wait_bars": 10,
            "ma_distance_multiplier": 1.01,
            "near_high_multiplier": 0.993,
            "rsi_threshold": 50.0,
        }
        self.assertTrue(should_enter_long(**inputs))
        self.assertFalse(should_enter_long(**{**inputs, "close": 103.0}))
        self.assertFalse(should_enter_long(**{**inputs, "high": 105.5}))
        self.assertFalse(should_enter_long(**{**inputs, "volume": 100.0}))
        self.assertFalse(should_enter_long(**{**inputs, "bars_since_sell": 10}))
        self.assertTrue(
            should_enter_long(**{**inputs, "bars_since_sell": 1, "ma_cross": True}),
        )

    def test_exit_levels_preserve_source_multipliers_and_strict_stop(self) -> None:
        self.assertAlmostEqual(take_profit_price(100.0, 1.15), 115.0)
        self.assertTrue(stop_loss_triggered(96.99, 100.0, 0.97))
        self.assertFalse(stop_loss_triggered(97.0, 100.0, 0.97))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DualMaResistanceBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            medium_period=strategy["medium_period"],
            slow_period=strategy["slow_period"],
            rsi_period=strategy["rsi_period"],
            volume_period=strategy["volume_period"],
            profit_target_multiplier=strategy["profit_target_multiplier"],
            stop_loss_multiplier=strategy["stop_loss_multiplier"],
            wait_bars=strategy["wait_bars"],
            ma_distance_multiplier=strategy["ma_distance_multiplier"],
            near_high_multiplier=strategy["near_high_multiplier"],
            rsi_threshold=strategy["rsi_threshold"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.medium_period)
        self.assertLess(config.medium_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)
        self.assertGreater(config.profit_target_multiplier, 1.0)
        self.assertLess(config.stop_loss_multiplier, 1.0)


if __name__ == "__main__":
    unittest.main()
