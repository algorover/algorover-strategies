import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.five_day_ema_trend_following import (
    FiveDayEmaTrendFollowing,
    FiveDayEmaTrendFollowingConfig,
)
from strategies.five_day_ema_trend_following.strategy import calculate_signal_levels


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = FiveDayEmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            ema_period=5,
            enable_extra_stop=False,
            stop_distance_ticks=5,
            risk_reward_ratio=3,
            show_sell_signals=True,
            show_buy_signals=True,
            use_extra_condition=False,
        )
        strategy = FiveDayEmaTrendFollowing(config)
        self.assertEqual(strategy.config.ema_period, 5)
        self.assertFalse(strategy.config.enable_extra_stop)
        self.assertEqual(strategy.config.risk_reward_ratio, 3)

    def test_long_signal_uses_previous_bar_and_default_levels(self) -> None:
        levels = calculate_signal_levels(
            previous_high=99.0,
            previous_low=95.0,
            previous_close=97.0,
            previous_ema=100.0,
            current_high=101.0,
            current_low=96.0,
            current_close=98.0,
            tick_size=0.1,
            enable_extra_stop=False,
            stop_distance_ticks=5,
            risk_reward_ratio=3,
            show_buy_signals=True,
            show_sell_signals=True,
            use_extra_condition=False,
        )
        self.assertTrue(levels.long_signal)
        self.assertEqual(levels.long_entry, 99.0)
        self.assertEqual(levels.long_stop, 95.0)
        self.assertEqual(levels.long_target, 111.0)
        self.assertFalse(levels.short_signal)

    def test_extra_stop_and_extra_condition_match_source(self) -> None:
        rejected = calculate_signal_levels(
            previous_high=99.0,
            previous_low=95.0,
            previous_close=98.0,
            previous_ema=100.0,
            current_high=101.0,
            current_low=96.0,
            current_close=97.0,
            tick_size=0.1,
            enable_extra_stop=True,
            stop_distance_ticks=5,
            risk_reward_ratio=3,
            show_buy_signals=True,
            show_sell_signals=False,
            use_extra_condition=True,
        )
        self.assertFalse(rejected.long_signal)

        accepted = calculate_signal_levels(
            previous_high=99.0,
            previous_low=95.0,
            previous_close=98.0,
            previous_ema=100.0,
            current_high=101.0,
            current_low=96.0,
            current_close=99.0,
            tick_size=0.1,
            enable_extra_stop=True,
            stop_distance_ticks=5,
            risk_reward_ratio=3,
            show_buy_signals=True,
            show_sell_signals=False,
            use_extra_condition=True,
        )
        self.assertTrue(accepted.long_signal)
        self.assertEqual(accepted.long_stop, 94.5)
        self.assertEqual(accepted.long_target, 112.5)

    def test_short_setup_is_calculated_without_implying_a_short_order(self) -> None:
        levels = calculate_signal_levels(
            previous_high=105.0,
            previous_low=101.0,
            previous_close=103.0,
            previous_ema=100.0,
            current_high=104.0,
            current_low=99.0,
            current_close=100.0,
            tick_size=0.1,
            enable_extra_stop=False,
            stop_distance_ticks=5,
            risk_reward_ratio=3,
            show_buy_signals=True,
            show_sell_signals=True,
            use_extra_condition=False,
        )
        self.assertTrue(levels.short_signal)
        self.assertEqual(levels.short_entry, 101.0)
        self.assertEqual(levels.short_stop, 105.0)
        self.assertEqual(levels.short_target, 89.0)
        self.assertFalse(levels.long_signal)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = FiveDayEmaTrendFollowingConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "five_day_ema_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, FiveDayEmaTrendFollowing)
        self.assertIs(descriptor.config_cls, FiveDayEmaTrendFollowingConfig)

    def test_marketplace_version_is_assigned_version(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(payload["slug"], "five-day-ema-trend-following")


if __name__ == "__main__":
    unittest.main()
