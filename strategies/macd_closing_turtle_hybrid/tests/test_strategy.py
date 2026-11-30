from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_closing_turtle_hybrid as strategy_package
from strategies.macd_closing_turtle_hybrid.strategy import MacdClosingTurtleHybridConfig
from strategies.macd_closing_turtle_hybrid.strategy import evaluate_signal_step


class SignalRulesTest(unittest.TestCase):
    def test_cross_up_preserves_long_direction(self) -> None:
        step = evaluate_signal_step(
            previous_macd=-1.0,
            previous_signal=-0.5,
            macd=0.2,
            signal=0.1,
            previous_histogram=-0.5,
            reenter_count=0,
            sculp_count=0,
            reenter_delay=2,
            sculp_delay=4,
        )
        self.assertEqual(step.entry_sides, ("LONG",))

    def test_cross_down_preserves_short_direction(self) -> None:
        step = evaluate_signal_step(
            previous_macd=1.0,
            previous_signal=0.5,
            macd=-0.2,
            signal=-0.1,
            previous_histogram=0.5,
            reenter_count=0,
            sculp_count=0,
            reenter_delay=2,
            sculp_delay=4,
        )
        self.assertEqual(step.entry_sides, ("SHORT",))

    def test_positive_histogram_reentry_uses_delay_and_long_direction(self) -> None:
        step = evaluate_signal_step(
            previous_macd=0.4,
            previous_signal=0.2,
            macd=0.6,
            signal=0.3,
            previous_histogram=0.2,
            reenter_count=1,
            sculp_count=0,
            reenter_delay=2,
            sculp_delay=4,
        )
        self.assertTrue(step.reenter)
        self.assertEqual(step.reenter_count, 0)
        self.assertEqual(step.entry_sides, ("LONG",))

    def test_positive_histogram_sculp_uses_delay_and_short_direction(self) -> None:
        step = evaluate_signal_step(
            previous_macd=0.8,
            previous_signal=0.2,
            macd=0.5,
            signal=0.2,
            previous_histogram=0.6,
            reenter_count=0,
            sculp_count=3,
            reenter_delay=2,
            sculp_delay=4,
        )
        self.assertTrue(step.sculp)
        self.assertTrue(step.slowdown)
        self.assertEqual(step.sculp_count, 0)
        self.assertEqual(step.entry_sides, ("SHORT",))

    def test_inactive_counters_decay_by_one(self) -> None:
        step = evaluate_signal_step(
            previous_macd=0.5,
            previous_signal=0.1,
            macd=0.5,
            signal=0.1,
            previous_histogram=0.4,
            reenter_count=2,
            sculp_count=2,
            reenter_delay=3,
            sculp_delay=4,
        )
        self.assertEqual(step.reenter_count, 1)
        self.assertEqual(step.sculp_count, 1)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdClosingTurtleHybridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            reenter_delay=2,
            sculp_delay=4,
            fast_length=12,
            slow_length=26,
            signal_smoothing=9,
            simple_oscillator=False,
            simple_signal=True,
            ema_period=21,
        )
        self.assertEqual(config.reenter_delay, 2)
        self.assertEqual(config.sculp_delay, 4)
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_smoothing, 9)
        self.assertFalse(config.simple_oscillator)
        self.assertTrue(config.simple_signal)
        self.assertEqual(config.ema_period, 21)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdClosingTurtleHybridConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        required_bars = config.slow_length + config.signal_smoothing - 1
        self.assertGreaterEqual(config.warmup_days * 12, required_bars)
        self.assertLess(config.fast_length, config.slow_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_closing_turtle_hybrid",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdClosingTurtleHybrid")
        self.assertEqual(descriptor.config_cls.__name__, "MacdClosingTurtleHybridConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdClosingTurtleHybrid", "MacdClosingTurtleHybridConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-closing-turtle-hybrid")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
