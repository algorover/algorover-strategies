from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import evwma_macd as strategy_package
from strategies.evwma_macd.strategy import EvwmaMacdConfig
from strategies.evwma_macd.strategy import _Evwma
from strategies.evwma_macd.strategy import cross_direction


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalRulesTest(unittest.TestCase):
    def test_cross_direction_preserves_long_and_short_signals(self) -> None:
        self.assertEqual(cross_direction(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(cross_direction(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(cross_direction(101.0, 100.0, 102.0, 100.0), 0)

    def test_evwma_uses_rolling_volume_sum_and_previous_value(self) -> None:
        indicator = _Evwma(2)
        indicator.update_raw(close=10.0, volume=2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 10.0)
        indicator.update_raw(close=14.0, volume=2.0)
        self.assertTrue(indicator.initialized)
        self.assertAlmostEqual(indicator.value or 0.0, 12.0)
        indicator.update_raw(close=16.0, volume=6.0)
        self.assertAlmostEqual(indicator.value or 0.0, 15.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = EvwmaMacdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_sum_length=10,
            slow_sum_length=20,
            signal_length=9,
            warmup_days=30,
        )
        self.assertEqual(config.fast_sum_length, 10)
        self.assertEqual(config.slow_sum_length, 20)
        self.assertEqual(config.signal_length, 9)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = EvwmaMacdConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_sum_length, config.slow_sum_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_sum_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("evwma_macd")
        self.assertEqual(descriptor.strategy_cls.__name__, "EvwmaMacdStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "EvwmaMacdConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(strategy_package.__all__, ["EvwmaMacdStrategy", "EvwmaMacdConfig"])

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "evwma-macd")


if __name__ == "__main__":
    unittest.main()
