from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide

from strategies.triple_ema_pullback_breakout.strategy import TripleEmaPullbackBreakout
from strategies.triple_ema_pullback_breakout.strategy import TripleEmaPullbackBreakoutConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class TripleEmaPullbackBreakoutTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("triple_ema_pullback_breakout", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, TripleEmaPullbackBreakout)
        self.assertIs(descriptor.config_cls, TripleEmaPullbackBreakoutConfig)

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = TripleEmaPullbackBreakoutConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL",
        )

        self.assertEqual(config.reward_risk_ratio, 2.0)
        self.assertEqual(config.min_stop_distance, 50.0)
        self.assertEqual(config.risk_per_trade_pct, 2.0)
        self.assertEqual(config.fast_ema_period, 25)
        self.assertEqual(config.medium_ema_period, 100)
        self.assertEqual(config.slow_ema_period, 200)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(TripleEmaPullbackBreakoutConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.medium_ema_period)
        self.assertLess(config.medium_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(config.warmup_days * 24 * 12, config.slow_ema_period)

    def test_entry_signal_preserves_long_and_short_direction(self) -> None:
        long_side = TripleEmaPullbackBreakout._entry_side(
            crossed_above=True,
            crossed_below=False,
            close=110.0,
            fast_ema=105.0,
            medium_ema=100.0,
            slow_ema=90.0,
            pullback_max_close=110.0,
            pullback_min_close=95.0,
        )
        short_side = TripleEmaPullbackBreakout._entry_side(
            crossed_above=False,
            crossed_below=True,
            close=90.0,
            fast_ema=95.0,
            medium_ema=100.0,
            slow_ema=110.0,
            pullback_max_close=105.0,
            pullback_min_close=90.0,
        )

        self.assertEqual(long_side, OrderSide.BUY)
        self.assertEqual(short_side, OrderSide.SELL)

    def test_pullback_must_remain_between_fast_and_slow_ema(self) -> None:
        side = TripleEmaPullbackBreakout._entry_side(
            crossed_above=True,
            crossed_below=False,
            close=110.0,
            fast_ema=105.0,
            medium_ema=100.0,
            slow_ema=90.0,
            pullback_max_close=110.0,
            pullback_min_close=85.0,
        )

        self.assertIsNone(side)

    def test_position_size_uses_equity_risk_and_stop_distance(self) -> None:
        quantity = TripleEmaPullbackBreakout._quantity_for_risk(
            equity=1000.0,
            risk_pct=2.0,
            stop_distance=100.0,
        )

        self.assertEqual(quantity, 0.2)

    def test_exit_levels_preserve_stop_and_reward_ratio(self) -> None:
        common = {
            "entry_price": 100.0,
            "risk_fraction": 0.1,
            "reward_risk_ratio": 2.0,
        }

        self.assertTrue(TripleEmaPullbackBreakout._exit_levels_hit(is_long=True, high=105.0, low=90.0, **common))
        self.assertTrue(TripleEmaPullbackBreakout._exit_levels_hit(is_long=True, high=120.0, low=95.0, **common))
        self.assertTrue(TripleEmaPullbackBreakout._exit_levels_hit(is_long=False, high=111.0, low=95.0, **common))
        self.assertTrue(TripleEmaPullbackBreakout._exit_levels_hit(is_long=False, high=105.0, low=80.0, **common))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
