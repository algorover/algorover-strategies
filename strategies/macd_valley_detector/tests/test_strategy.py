from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_valley_detector as strategy_package
from strategies.macd_valley_detector.strategy import MacdValleyDetectorConfig
from strategies.macd_valley_detector.strategy import is_macd_valley
from strategies.macd_valley_detector.strategy import macd_signal


class SignalRulesTest(unittest.TestCase):
    def test_zero_crosses_preserve_entry_direction(self) -> None:
        self.assertEqual(macd_signal(-0.1, 0.1), "LONG")
        self.assertEqual(macd_signal(0.1, -0.1), "SHORT")
        self.assertIsNone(macd_signal(-0.2, -0.1))

    def test_valley_preserves_threshold_and_negative_delta(self) -> None:
        self.assertTrue(is_macd_valley(-0.2, -0.5, -0.3, -0.4, -0.4))
        self.assertFalse(is_macd_valley(-0.2, -0.5, 0.1, -0.4, -0.4))
        self.assertFalse(is_macd_valley(-0.2, -0.5, -0.3, -0.39, -0.4))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdValleyDetectorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            valley_macd_threshold=-0.4,
            valley_take_profit_offset=7.0,
            long_take_profit_offset=0.3,
            warmup_days=2,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.valley_macd_threshold, -0.4)
        self.assertEqual(config.valley_take_profit_offset, 7.0)
        self.assertEqual(config.long_take_profit_offset, 0.3)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdValleyDetectorConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_valley_detector",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdValleyDetector")
        self.assertEqual(descriptor.config_cls.__name__, "MacdValleyDetectorConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdValleyDetector", "MacdValleyDetectorConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-valley-detector")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
