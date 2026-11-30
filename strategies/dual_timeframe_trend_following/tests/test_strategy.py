from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_timeframe_trend_following as package
from strategies.dual_timeframe_trend_following.strategy import DualTimeframeTrendFollowing
from strategies.dual_timeframe_trend_following.strategy import DualTimeframeTrendFollowingConfig
from strategies.dual_timeframe_trend_following.strategy import PineAtr
from strategies.dual_timeframe_trend_following.strategy import PineEma
from strategies.dual_timeframe_trend_following.strategy import protective_exit_hit
from strategies.dual_timeframe_trend_following.strategy import source_signals


class DualTimeframeTrendFollowingTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = DualTimeframeTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.ema_fast_length, 20)
        self.assertEqual(config.ema_slow_length, 50)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.stop_atr_multiplier, 1.5)
        self.assertEqual(config.take_profit_atr_multiplier, 3.0)
        self.assertEqual(config.risk_percent, 2.0)

    def test_pine_ema_uses_sma_seed_then_recurrence(self):
        ema = PineEma(3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(6.0), 4.0)

    def test_pine_atr_uses_true_range_and_rma(self):
        atr = PineAtr(3)

        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(atr.update(13.0, 10.0, 12.0))
        self.assertEqual(atr.update(15.0, 11.0, 14.0), 3.0)
        self.assertAlmostEqual(atr.update(18.0, 15.0, 17.0), 10.0 / 3.0)

    def test_source_signals_preserve_persistent_direction_and_short_gate(self):
        self.assertEqual(
            source_signals(
                chart_fast_ema=101.0,
                chart_slow_ema=100.0,
                hourly_fast_ema=101.0,
                hourly_slow_ema=100.0,
                short_trade_count=0,
                highest_close=100.0,
            ),
            (True, False),
        )
        self.assertEqual(
            source_signals(
                chart_fast_ema=99.0,
                chart_slow_ema=100.0,
                hourly_fast_ema=99.0,
                hourly_slow_ema=100.0,
                short_trade_count=49,
                highest_close=100.0,
            ),
            (False, True),
        )
        self.assertEqual(
            source_signals(
                chart_fast_ema=99.0,
                chart_slow_ema=100.0,
                hourly_fast_ema=99.0,
                hourly_slow_ema=100.0,
                short_trade_count=50,
                highest_close=100.0,
            ),
            (False, False),
        )

    def test_protective_exit_preserves_long_and_short_levels(self):
        self.assertTrue(
            protective_exit_hit(
                is_long=True,
                high=104.0,
                low=98.0,
                stop_price=98.5,
                limit_price=103.0,
            )
        )
        self.assertFalse(
            protective_exit_hit(
                is_long=False,
                high=101.0,
                low=97.5,
                stop_price=101.5,
                limit_price=97.0,
            )
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualTimeframeTrendFollowingConfig(**values)

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_slow_length)

    def test_package_exports_and_discovery(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DualTimeframeTrendFollowingConfig])
        self.assertEqual(strategies, [DualTimeframeTrendFollowing])
        self.assertIsNotNone(resolve_strategy("dual_timeframe_trend_following", strategies_root=Path(__file__).resolve().parents[2]))


if __name__ == "__main__":
    unittest.main()
