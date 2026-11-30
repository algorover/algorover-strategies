from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies import dynamic_moving_average_tracking_strategy as strategy_package
from strategies.dynamic_moving_average_tracking_strategy.strategy import (
    DynamicMovingAverageTrackingConfig,
)
from strategies.dynamic_moving_average_tracking_strategy.strategy import heikin_ashi_values
from strategies.dynamic_moving_average_tracking_strategy.strategy import profit_exit_reason
from strategies.dynamic_moving_average_tracking_strategy.strategy import select_price_source
from strategies.dynamic_moving_average_tracking_strategy.strategy import signal_direction
from strategies.dynamic_moving_average_tracking_strategy.strategy import update_trailing_stop


class SignalHelperTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicMovingAverageTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            allow_buy=True,
            allow_sell=False,
            use_heikin_ashi=False,
            price_source="open",
            moving_average_type="HMA",
            ma_period=2,
            sensitivity=1.0,
            atr_period=11,
            take_profit=50000.0,
            stop_loss=50000.0,
        )
        self.assertTrue(config.allow_buy)
        self.assertFalse(config.allow_sell)
        self.assertEqual(config.price_source, "open")
        self.assertEqual(config.moving_average_type, "HMA")
        self.assertEqual(config.ma_period, 2)
        self.assertEqual(config.atr_period, 11)

    def test_price_sources(self) -> None:
        values = dict(open_=10.0, high=14.0, low=8.0, close=12.0)
        self.assertEqual(select_price_source(**values, source="open"), 10.0)
        self.assertEqual(select_price_source(**values, source="hl2"), 11.0)
        self.assertEqual(select_price_source(**values, source="hlc3"), 34.0 / 3.0)
        self.assertEqual(select_price_source(**values, source="hlcc4"), 11.5)
        self.assertEqual(select_price_source(**values, source="ohlc4"), 11.0)

    def test_heikin_ashi_seed_and_follow_up(self) -> None:
        first = heikin_ashi_values(
            open_=10.0,
            high=14.0,
            low=8.0,
            close=12.0,
            previous_open=None,
            previous_close=None,
        )
        self.assertEqual(first, (11.0, 14.0, 8.0, 11.0))
        second = heikin_ashi_values(
            open_=12.0,
            high=15.0,
            low=9.0,
            close=14.0,
            previous_open=first[0],
            previous_close=first[3],
        )
        self.assertEqual(second, (11.0, 15.0, 9.0, 12.5))

    def test_trailing_stop_rises_and_falls_without_loosening(self) -> None:
        rising = update_trailing_stop(
            source=110.0,
            previous_source=105.0,
            previous_stop=100.0,
            loss_distance=5.0,
        )
        self.assertEqual(rising, 105.0)
        still_rising = update_trailing_stop(
            source=108.0,
            previous_source=110.0,
            previous_stop=rising,
            loss_distance=5.0,
        )
        self.assertEqual(still_rising, 105.0)
        falling = update_trailing_stop(
            source=90.0,
            previous_source=95.0,
            previous_stop=100.0,
            loss_distance=5.0,
        )
        self.assertEqual(falling, 95.0)

    def test_signal_direction_preserves_cross_polarity(self) -> None:
        self.assertEqual(
            signal_direction(
                previous_ma=99.0,
                previous_stop=100.0,
                moving_average=102.0,
                trailing_stop=101.0,
                source=103.0,
            ),
            "LONG",
        )
        self.assertEqual(
            signal_direction(
                previous_ma=101.0,
                previous_stop=100.0,
                moving_average=98.0,
                trailing_stop=99.0,
                source=97.0,
            ),
            "SHORT",
        )

    def test_profit_exit_uses_strict_dollar_thresholds(self) -> None:
        self.assertIsNone(profit_exit_reason(open_profit=50000.0, take_profit=50000.0, stop_loss=50000.0))
        self.assertEqual(
            profit_exit_reason(open_profit=50000.01, take_profit=50000.0, stop_loss=50000.0),
            "TP",
        )
        self.assertEqual(
            profit_exit_reason(open_profit=-50000.01, take_profit=50000.0, stop_loss=50000.0),
            "SL",
        )


class PackageTests(unittest.TestCase):
    def test_package_exports_exact_strategy_pair(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicMovingAverageTracking", "DynamicMovingAverageTrackingConfig"],
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicMovingAverageTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertTrue(config.allow_buy or config.allow_sell)

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy(
            "dynamic_moving_average_tracking_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)

    def test_marketplace_version_is_semver(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
