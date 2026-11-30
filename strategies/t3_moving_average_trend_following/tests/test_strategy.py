from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.t3_moving_average_trend_following as package
from strategies.t3_moving_average_trend_following.strategy import ExitLevels
from strategies.t3_moving_average_trend_following.strategy import LemonTdfiState
from strategies.t3_moving_average_trend_following.strategy import T3MovingAverageTrendFollowing
from strategies.t3_moving_average_trend_following.strategy import T3MovingAverageTrendFollowingConfig
from strategies.t3_moving_average_trend_following.strategy import T3State
from strategies.t3_moving_average_trend_following.strategy import build_exit_levels
from strategies.t3_moving_average_trend_following.strategy import exit_triggered
from strategies.t3_moving_average_trend_following.strategy import update_trailing_stop


class T3MovingAverageTrendFollowingTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_input_defaults(self):
        config = T3MovingAverageTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.lookback_period, 14)
        self.assertEqual(config.t3_length, 200)
        self.assertEqual(config.t3_factor, 0.7)
        self.assertEqual(config.trailing_stop_percent, 1.5)
        self.assertEqual(config.trailing_stop_activation_percent, 1.0)
        self.assertEqual(config.tdfi_length, 14)
        self.assertEqual(config.fixed_risk_reward, 1.8)
        self.assertEqual(config.partial_exit_percent, 50.0)
        self.assertIsNotNone(T3MovingAverageTrendFollowing(config))

    def test_t3_uses_the_six_stage_source_formula(self):
        state = T3State(period=2, factor=0.7)

        self.assertAlmostEqual(state.update(100.0), 100.0)
        next_value = state.update(110.0)
        self.assertGreater(next_value, 100.0)
        self.assertLess(next_value, 110.0)

    def test_lemon_cross_keeps_source_signal_direction(self):
        state = LemonTdfiState(lookback_period=2, tdfi_length=2)

        self.assertFalse(state.update(101.0, 99.0, 100.0, 100.0).long_entry)
        self.assertFalse(state.update(101.0, 99.0, 99.0, 100.0).long_entry)
        signal = state.update(104.0, 101.0, 103.0, 100.0)

        self.assertTrue(signal.long_entry)
        self.assertFalse(signal.short_entry)

    def test_trailing_stops_activate_and_only_ratchet(self):
        inactive = update_trailing_stop(
            is_long=True,
            average_entry=100.0,
            favorable_extreme=101.0,
            current_stop=None,
            activation_percent=1.0,
            trailing_percent=1.5,
        )
        active = update_trailing_stop(
            is_long=True,
            average_entry=100.0,
            favorable_extreme=102.0,
            current_stop=None,
            activation_percent=1.0,
            trailing_percent=1.5,
        )
        ratcheted = update_trailing_stop(
            is_long=True,
            average_entry=100.0,
            favorable_extreme=101.5,
            current_stop=active,
            activation_percent=1.0,
            trailing_percent=1.5,
        )

        self.assertIsNone(inactive)
        self.assertAlmostEqual(active, 100.47)
        self.assertEqual(ratcheted, active)

    def test_fixed_and_trailing_stops_combine_with_source_risk_reward(self):
        long_levels = build_exit_levels(
            is_long=True,
            average_entry=100.0,
            fixed_stop=95.0,
            trailing_stop=98.0,
            fixed_risk_reward=1.8,
        )
        short_levels = build_exit_levels(
            is_long=False,
            average_entry=100.0,
            fixed_stop=105.0,
            trailing_stop=102.0,
            fixed_risk_reward=1.8,
        )

        self.assertEqual(long_levels, ExitLevels(stop=98.0, target=109.0))
        self.assertEqual(short_levels, ExitLevels(stop=102.0, target=91.0))
        self.assertTrue(
            exit_triggered(
                is_long=True,
                open_price=100.0,
                high=110.0,
                low=99.0,
                levels=long_levels,
            )
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = T3MovingAverageTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(config.instrument_id.value, market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [T3MovingAverageTrendFollowingConfig])
        self.assertEqual(strategies, [T3MovingAverageTrendFollowing])


if __name__ == "__main__":
    unittest.main()
