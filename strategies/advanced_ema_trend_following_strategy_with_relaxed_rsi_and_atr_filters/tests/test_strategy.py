import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.advanced_ema_trend_following_strategy_with_relaxed_rsi_and_atr_filters as package
from strategies.advanced_ema_trend_following_strategy_with_relaxed_rsi_and_atr_filters import AdvancedEmaTrendFollowing
from strategies.advanced_ema_trend_following_strategy_with_relaxed_rsi_and_atr_filters import AdvancedEmaTrendFollowingConfig
from strategies.advanced_ema_trend_following_strategy_with_relaxed_rsi_and_atr_filters.strategy import evaluate_signal


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = AdvancedEmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.short_ema_length, 20)
        self.assertEqual(config.long_ema_length, 50)
        self.assertEqual(config.trend_ema_length, 200)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.order_fraction, 0.10)

    def test_entries_require_crossover_and_trend_agreement(self):
        self.assertEqual(
            evaluate_signal(
                previous_short_ema=99.0,
                previous_long_ema=100.0,
                short_ema=101.0,
                long_ema=100.0,
                trend_ema=95.0,
                close=105.0,
            ),
            (True, False, False, True),
        )
        self.assertEqual(
            evaluate_signal(
                previous_short_ema=101.0,
                previous_long_ema=100.0,
                short_ema=99.0,
                long_ema=100.0,
                trend_ema=105.0,
                close=95.0,
            ),
            (False, True, True, False),
        )

    def test_opposite_cross_still_exits_when_trend_blocks_entry(self):
        self.assertEqual(
            evaluate_signal(
                previous_short_ema=99.0,
                previous_long_ema=100.0,
                short_ema=101.0,
                long_ema=100.0,
                trend_ema=110.0,
                close=105.0,
            ),
            (False, False, False, True),
        )
        self.assertEqual(
            evaluate_signal(
                previous_short_ema=101.0,
                previous_long_ema=100.0,
                short_ema=99.0,
                long_ema=100.0,
                trend_ema=90.0,
                close=95.0,
            ),
            (False, False, True, False),
        )

    def test_equal_previous_values_follow_pine_crossover_semantics(self):
        self.assertEqual(
            evaluate_signal(
                previous_short_ema=100.0,
                previous_long_ema=100.0,
                short_ema=101.0,
                long_ema=100.0,
                trend_ema=90.0,
                close=105.0,
            ),
            (True, False, False, True),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = AdvancedEmaTrendFollowingConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            short_ema_length=strategy_data["short_ema_length"],
            long_ema_length=strategy_data["long_ema_length"],
            trend_ema_length=strategy_data["trend_ema_length"],
            rsi_length=strategy_data["rsi_length"],
            atr_length=strategy_data["atr_length"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertIsInstance(AdvancedEmaTrendFollowing(config), AdvancedEmaTrendFollowing)
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertLess(config.short_ema_length, config.long_ema_length)
        self.assertLess(config.long_ema_length, config.trend_ema_length)
        self.assertEqual(config.warmup_days, strategy_data["warmup_days"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exact_strategy_pair(self):
        self.assertEqual(
            package.__all__,
            ["AdvancedEmaTrendFollowing", "AdvancedEmaTrendFollowingConfig"],
        )
        self.assertTrue(issubclass(AdvancedEmaTrendFollowingConfig, StrategyConfig))
        self.assertTrue(issubclass(AdvancedEmaTrendFollowing, Strategy))

    def test_marketplace_version_and_identity(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(
            manifest["slug"],
            "advanced-ema-trend-following-strategy-with-relaxed-rsi-and-atr-filters",
        )
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")


if __name__ == "__main__":
    unittest.main()
