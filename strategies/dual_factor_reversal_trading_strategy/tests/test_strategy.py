import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_factor_reversal_trading_strategy import DualFactorReversalStrategy
from strategies.dual_factor_reversal_trading_strategy import DualFactorReversalStrategyConfig
from strategies.dual_factor_reversal_trading_strategy.strategy import ExtractingTrendTracker
from strategies.dual_factor_reversal_trading_strategy.strategy import reversal123_state


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualFactorReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            ett_length=20,
            ett_delta=0.5,
            ett_trigger=0.0,
            trade_reverse=False,
        )
        strategy = DualFactorReversalStrategy(config)
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertEqual(strategy.config.ett_length, 20)

    def test_reversal_state_preserves_fmz_direction_and_stickiness(self):
        self.assertEqual(
            reversal123_state((10.0, 12.0, 13.0), fast=60.0, slow=65.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((12.0, 10.0, 9.0), fast=40.0, slow=35.0, level=50.0, previous=0),
            -1,
        )
        self.assertEqual(
            reversal123_state((10.0, 11.0, 10.5), fast=50.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_trend_tracker_requires_full_mean_window(self):
        tracker = ExtractingTrendTracker(length=2, delta=0.1, trigger=0.0)
        for price in (1.0, 2.0, 3.0, 4.0, 5.0):
            self.assertEqual(tracker.update(price), 0)
        tracker.update(6.0)
        self.assertTrue(tracker.ready)
        self.assertIn(tracker.position, (-1, 1))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        instrument_id = InstrumentId.from_str(strategy_values.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_values.pop("bar_type"))
        config = DualFactorReversalStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_values,
        )
        DualFactorReversalStrategy(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
