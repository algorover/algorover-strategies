from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_al_brooks_trend_following as strategy_package
from strategies.macd_al_brooks_trend_following.strategy import MacdAlBrooksTrendFollowingConfig
from strategies.macd_al_brooks_trend_following.strategy import fmz_signal
from strategies.macd_al_brooks_trend_following.strategy import protective_exit
from strategies.macd_al_brooks_trend_following.strategy import protective_prices


class SignalRulesTest(unittest.TestCase):
    def test_long_and_short_states_preserve_fmz_direction(self) -> None:
        self.assertEqual(
            fmz_signal(
                close=105.0,
                open_price=99.0,
                sma=100.0,
                macd_line=2.0,
                signal_line=1.0,
                candle_type="Close",
            ),
            "LONG",
        )
        self.assertEqual(
            fmz_signal(
                close=95.0,
                open_price=101.0,
                sma=100.0,
                macd_line=-2.0,
                signal_line=-1.0,
                candle_type="Close",
            ),
            "SHORT",
        )

    def test_signal_is_a_state_condition_not_a_crossover(self) -> None:
        self.assertEqual(
            fmz_signal(
                close=105.0,
                open_price=105.0,
                sma=100.0,
                macd_line=3.0,
                signal_line=1.0,
                candle_type="Close",
            ),
            "LONG",
        )

    def test_open_candle_option_changes_only_trend_comparison_price(self) -> None:
        self.assertEqual(
            fmz_signal(
                close=95.0,
                open_price=105.0,
                sma=100.0,
                macd_line=2.0,
                signal_line=1.0,
                candle_type="Open",
            ),
            "LONG",
        )

    def test_neutral_state_closes_positions(self) -> None:
        self.assertEqual(
            fmz_signal(
                close=105.0,
                open_price=105.0,
                sma=100.0,
                macd_line=-1.0,
                signal_line=-2.0,
                candle_type="Close",
            ),
            "FLAT",
        )

    def test_protective_prices_preserve_fixed_risk_reward_ratio(self) -> None:
        self.assertEqual(protective_prices(100.0, "LONG", 0.01, 2.0), (99.0, 102.0))
        self.assertEqual(protective_prices(100.0, "SHORT", 0.01, 2.0), (101.0, 98.0))

    def test_protective_exit_uses_stop_priority_for_ambiguous_bar(self) -> None:
        self.assertEqual(protective_exit("LONG", 98.0, 103.0, 99.0, 102.0), "STOP")
        self.assertEqual(protective_exit("SHORT", 97.0, 102.0, 101.0, 98.0), "STOP")


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdAlBrooksTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("DOGEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("DOGEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=52,
            risk_reward_ratio=2.0,
            stop_loss_buffer=0.01,
            candle_type="Close",
            warmup_days=60,
        )
        self.assertEqual(config.length, 52)
        self.assertEqual(config.risk_reward_ratio, 2.0)
        self.assertEqual(config.stop_loss_buffer, 0.01)
        self.assertEqual(config.candle_type, "Close")

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdAlBrooksTrendFollowingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.risk_reward_ratio, 1.0)
        self.assertGreaterEqual(config.stop_loss_buffer, 0.001)
        self.assertGreaterEqual(config.warmup_days, config.length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_al_brooks_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdAlBrooksTrendFollowing")
        self.assertEqual(descriptor.config_cls.__name__, "MacdAlBrooksTrendFollowingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdAlBrooksTrendFollowing", "MacdAlBrooksTrendFollowingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-al-brooks-trend-following")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
