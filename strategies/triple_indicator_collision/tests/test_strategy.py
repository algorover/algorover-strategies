from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import triple_indicator_collision as strategy_package
from strategies.triple_indicator_collision.strategy import TripleIndicatorCollisionConfig
from strategies.triple_indicator_collision.strategy import _Macd
from strategies.triple_indicator_collision.strategy import _Rsi
from strategies.triple_indicator_collision.strategy import signal_direction


class SignalRulesTest(unittest.TestCase):
    def test_long_requires_all_three_strict_bullish_comparisons(self) -> None:
        self.assertEqual(signal_direction(101.0, 100.0, 1.0, 0.5, 55.0, 50.0), "LONG")
        self.assertIsNone(signal_direction(100.0, 100.0, 1.0, 0.5, 55.0, 50.0))
        self.assertIsNone(signal_direction(101.0, 100.0, 0.5, 0.5, 55.0, 50.0))
        self.assertIsNone(signal_direction(101.0, 100.0, 1.0, 0.5, 50.0, 50.0))

    def test_short_requires_all_three_strict_bearish_comparisons(self) -> None:
        self.assertEqual(signal_direction(99.0, 100.0, -1.0, -0.5, 45.0, 50.0), "SHORT")
        self.assertIsNone(signal_direction(100.0, 100.0, -1.0, -0.5, 45.0, 50.0))
        self.assertIsNone(signal_direction(99.0, 100.0, -0.5, -0.5, 45.0, 50.0))
        self.assertIsNone(signal_direction(99.0, 100.0, -1.0, -0.5, 50.0, 50.0))

    def test_mixed_comparisons_do_not_emit_a_direction(self) -> None:
        self.assertIsNone(signal_direction(101.0, 100.0, -1.0, -0.5, 55.0, 50.0))

    def test_rsi_and_macd_initialize_from_source_lengths(self) -> None:
        rsi = _Rsi(14)
        macd = _Macd(12, 26, 20)
        for close in range(1, 50):
            value = float(close)
            rsi.update_raw(value)
            macd.update_raw(value)
        self.assertTrue(rsi.initialized)
        self.assertEqual(rsi.value, 100.0)
        self.assertTrue(macd.initialized)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = TripleIndicatorCollisionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_length=20,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=20,
            rsi_length=14,
            rsi_signal_length=20,
            order_quantity=1.0,
            warmup_days=2,
        )
        self.assertEqual(
            (
                config.ema_length,
                config.macd_fast_length,
                config.macd_slow_length,
                config.macd_signal_length,
                config.rsi_length,
                config.rsi_signal_length,
            ),
            (20, 12, 26, 20, 14, 20),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = TripleIndicatorCollisionConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        required_bars = max(
            config.ema_length,
            config.macd_slow_length + config.macd_signal_length,
            config.rsi_length + config.rsi_signal_length,
        )
        self.assertGreaterEqual(config.warmup_days * 24, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("triple_indicator_collision", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "TripleIndicatorCollision")
        self.assertEqual(descriptor.config_cls.__name__, "TripleIndicatorCollisionConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["TripleIndicatorCollision", "TripleIndicatorCollisionConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "triple-indicator-collision")


if __name__ == "__main__":
    unittest.main()
