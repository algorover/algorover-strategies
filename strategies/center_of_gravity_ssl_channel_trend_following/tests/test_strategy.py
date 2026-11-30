from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.center_of_gravity_ssl_channel_trend_following.strategy import (
    CenterOfGravitySslChannelTrendFollowing,
)
from strategies.center_of_gravity_ssl_channel_trend_following.strategy import (
    CenterOfGravitySslChannelTrendFollowingConfig,
)
from strategies.center_of_gravity_ssl_channel_trend_following.strategy import (
    linear_regression_value,
)
from strategies.center_of_gravity_ssl_channel_trend_following.strategy import signal_conditions
from strategies.center_of_gravity_ssl_channel_trend_following.strategy import stop_triggered


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = CenterOfGravitySslChannelTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            sma_high_period=12,
            sma_low_period=13,
            cog_length=25,
            cog_offset=5,
            cog_percent=6.0,
            roc_length=2,
            roc_percent=10.0,
            atr_period=1,
            atr_multiplier=2.0,
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_equivalent_leverage=1.0,
            max_total_exposure_fraction=1.001,
            warmup_days=3,
        )
        self.assertIsInstance(CenterOfGravitySslChannelTrendFollowing(config), CenterOfGravitySslChannelTrendFollowing)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = CenterOfGravitySslChannelTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertGreaterEqual(config.warmup_days * 24, config.cog_length)

    def test_linear_regression_applies_offset(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(linear_regression_value(values, 0), 5.0)
        self.assertAlmostEqual(linear_regression_value(values, 2), 3.0)

    def test_cog_direction_persists_inside_bands(self) -> None:
        result = signal_conditions(
            close=100.0,
            sma_high=101.0,
            sma_low=99.0,
            regression=100.0,
            cog_percent=6.0,
            ema_roc=0.0,
            roc_percent=10.0,
            previous_cog_position=1,
            previous_hlv=-1,
        )
        self.assertEqual(result.cog_position, 1)
        self.assertEqual(result.hlv, -1)
        self.assertTrue(result.long_condition)
        self.assertFalse(result.short_condition)

    def test_ssl_and_roc_can_produce_short_condition(self) -> None:
        result = signal_conditions(
            close=95.0,
            sma_high=100.0,
            sma_low=96.0,
            regression=95.0,
            cog_percent=6.0,
            ema_roc=-6.0,
            roc_percent=10.0,
            previous_cog_position=0,
            previous_hlv=1,
        )
        self.assertEqual(result.hlv, -1)
        self.assertTrue(result.short_condition)

    def test_stop_uses_bar_extremes_for_both_directions(self) -> None:
        self.assertTrue(stop_triggered(is_long=True, stop_price=98.0, high=101.0, low=97.0))
        self.assertTrue(stop_triggered(is_long=False, stop_price=102.0, high=103.0, low=99.0))
        self.assertFalse(stop_triggered(is_long=True, stop_price=None, high=103.0, low=90.0))


if __name__ == "__main__":
    unittest.main()
