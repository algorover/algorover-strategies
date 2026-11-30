from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ssl_baseline_trend_following.strategy import _SeededAverage
from strategies.ssl_baseline_trend_following.strategy import SslBaselineTrendFollowing
from strategies.ssl_baseline_trend_following.strategy import SslBaselineTrendFollowingConfig
from strategies.ssl_baseline_trend_following.strategy import channel_signal
from strategies.ssl_baseline_trend_following.strategy import protective_exit_hit
from strategies.ssl_baseline_trend_following.strategy import stop_distance
from strategies.ssl_baseline_trend_following.strategy import true_range


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = SslBaselineTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            baseline_length=30,
            channel_multiplier=0.2,
            atr_length=14,
            atr_multiplier=4.0,
            stop_percent=3.0,
            stop_lookback=30,
            risk_reward=2.0,
            account_risk_percent=1.0,
            stop_type="ATR",
            use_true_range=True,
            warmup_days=7,
        )
        self.assertIsInstance(SslBaselineTrendFollowing(config), SslBaselineTrendFollowing)

    def test_seeded_ema_matches_sma_seed_then_ema_update(self) -> None:
        average = _SeededAverage(3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(6.0), 4.0)

    def test_channel_signal_preserves_both_directions_and_neutral_zone(self) -> None:
        self.assertEqual(channel_signal(close=103.0, baseline=100.0, range_average=10.0, multiplier=0.2), 1)
        self.assertEqual(channel_signal(close=97.0, baseline=100.0, range_average=10.0, multiplier=0.2), -1)
        self.assertEqual(channel_signal(close=101.0, baseline=100.0, range_average=10.0, multiplier=0.2), 0)

    def test_true_range_and_default_atr_risk_distances(self) -> None:
        self.assertEqual(true_range(110.0, 105.0, 100.0), 10.0)
        distance = stop_distance(
            stop_type="ATR",
            close=100.0,
            atr=2.5,
            atr_multiplier=4.0,
            stop_percent=3.0,
            recent_low=90.0,
            recent_high=110.0,
            is_long=True,
        )
        self.assertEqual(distance, 10.0)
        self.assertTrue(protective_exit_hit(high=121.0, low=99.0, entry=100.0, stop=10.0, target=20.0, is_long=True))
        self.assertTrue(protective_exit_hit(high=111.0, low=99.0, entry=100.0, stop=10.0, target=20.0, is_long=False))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = SslBaselineTrendFollowingConfig(
            **strategy,
        )
        self.assertIsInstance(config.instrument_id, InstrumentId)
        self.assertIsInstance(config.bar_type, BarType)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("ssl_baseline_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
