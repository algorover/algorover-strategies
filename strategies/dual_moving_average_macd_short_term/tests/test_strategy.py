from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_moving_average_macd_short_term as strategy_package
from strategies.dual_moving_average_macd_short_term.strategy import DualMovingAverageMacdShortTermConfig
from strategies.dual_moving_average_macd_short_term.strategy import _StochasticK
from strategies.dual_moving_average_macd_short_term.strategy import exit_triggered
from strategies.dual_moving_average_macd_short_term.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_signal_preserves_all_fmz_gates(self) -> None:
        values = {
            "proximity": True,
            "close": 102.0,
            "ema_fast": 101.0,
            "ema_slow": 100.0,
            "previous_k": 19.0,
            "k": 21.0,
            "histogram": 0.0,
            "oversold": 20.0,
            "overbought": 80.0,
        }
        self.assertEqual(fmz_signal(**values), "LONG")
        for key, replacement in (
            ("proximity", False),
            ("close", 100.0),
            ("ema_slow", 102.0),
            ("previous_k", 21.0),
            ("histogram", -0.1),
        ):
            changed = dict(values)
            changed[key] = replacement
            self.assertIsNone(fmz_signal(**changed), key)

    def test_short_signal_preserves_all_fmz_gates(self) -> None:
        self.assertEqual(
            fmz_signal(
                proximity=True,
                close=98.0,
                ema_fast=99.0,
                ema_slow=100.0,
                previous_k=81.0,
                k=79.0,
                histogram=0.0,
                oversold=20.0,
                overbought=80.0,
            ),
            "SHORT",
        )

    def test_stochastic_uses_four_bars_and_three_value_smoothing(self) -> None:
        indicator = _StochasticK(4)
        for close in (1.0, 2.0, 3.0, 4.0, 4.0):
            indicator.update_raw(close, close, 0.0)
        self.assertFalse(indicator.initialized)
        indicator.update_raw(4.0, 4.0, 0.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 100.0)

    def test_tick_distance_exits_work_for_both_directions(self) -> None:
        common = {
            "entry": 100.0,
            "tick_size": 0.1,
            "take_profit_ticks": 200,
            "stop_loss_ticks": 200,
        }
        self.assertTrue(exit_triggered(position="LONG", high=120.0, low=99.0, **common))
        self.assertTrue(exit_triggered(position="LONG", high=101.0, low=80.0, **common))
        self.assertTrue(exit_triggered(position="SHORT", high=101.0, low=80.0, **common))
        self.assertTrue(exit_triggered(position="SHORT", high=120.0, low=99.0, **common))
        self.assertFalse(exit_triggered(position="LONG", high=119.9, low=80.1, **common))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMovingAverageMacdShortTermConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_fast_length=50,
            ema_slow_length=100,
            stochastic_length=4,
            overbought=80.0,
            oversold=20.0,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=10,
            take_profit_ticks=200,
            stop_loss_ticks=200,
            order_fraction=0.372035,
            warmup_days=5,
        )
        self.assertEqual((config.ema_fast_length, config.ema_slow_length), (50, 100))
        self.assertEqual(
            (config.macd_fast_length, config.macd_slow_length, config.macd_signal_length),
            (12, 26, 10),
        )
        self.assertEqual((config.take_profit_ticks, config.stop_loss_ticks), (200, 200))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualMovingAverageMacdShortTermConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_fast_length, config.ema_slow_length)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertLess(config.oversold, config.overbought)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_slow_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_macd_short_term",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DualMovingAverageMacdShortTerm")
        self.assertEqual(descriptor.config_cls.__name__, "DualMovingAverageMacdShortTermConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualMovingAverageMacdShortTerm", "DualMovingAverageMacdShortTermConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-moving-average-macd-short-term")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
