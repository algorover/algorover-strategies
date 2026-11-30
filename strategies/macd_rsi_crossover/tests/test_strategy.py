from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_rsi_crossover as strategy_package
from strategies.macd_rsi_crossover.strategy import MacdRsiCrossoverConfig
from strategies.macd_rsi_crossover.strategy import _Rsi
from strategies.macd_rsi_crossover.strategy import signal_actions


class SignalRulesTest(unittest.TestCase):
    def test_entry_requires_bullish_cross_and_recent_oversold_rsi(self) -> None:
        enter, close = signal_actions(
            previous_macd=-1.0,
            previous_signal=-0.5,
            macd=0.2,
            signal=0.1,
            recent_rsi=(34.0, 40.0, 45.0),
            rsi_oversold=35.0,
            rsi_overbought=80.0,
        )
        self.assertTrue(enter)
        self.assertFalse(close)

    def test_entry_rejects_cross_without_recent_oversold_rsi(self) -> None:
        enter, _ = signal_actions(
            previous_macd=-1.0,
            previous_signal=-0.5,
            macd=0.2,
            signal=0.1,
            recent_rsi=(36.0, 40.0, 45.0),
            rsi_oversold=35.0,
            rsi_overbought=80.0,
        )
        self.assertFalse(enter)

    def test_close_requires_bearish_cross_and_recent_overbought_rsi(self) -> None:
        enter, close = signal_actions(
            previous_macd=1.0,
            previous_signal=0.5,
            macd=-0.2,
            signal=-0.1,
            recent_rsi=(70.0, 81.0, 75.0),
            rsi_oversold=35.0,
            rsi_overbought=80.0,
        )
        self.assertFalse(enter)
        self.assertTrue(close)

    def test_rsi_uses_wilder_seed_and_extreme_rules(self) -> None:
        rising = _Rsi(3)
        for close in (1.0, 2.0, 3.0, 4.0):
            rising.update_raw(close)
        self.assertTrue(rising.initialized)
        self.assertEqual(rising.value, 100.0)

        falling = _Rsi(3)
        for close in (4.0, 3.0, 2.0, 1.0):
            falling.update_raw(close)
        self.assertTrue(falling.initialized)
        self.assertEqual(falling.value, 0.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdRsiCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            rsi_oversold=35,
            rsi_overbought=80,
            rsi_length=14,
            order_quantity=1.0,
            warmup_days=40,
        )
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.rsi_oversold, 35)
        self.assertEqual(config.rsi_overbought, 80)
        self.assertEqual(config.rsi_length, 14)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdRsiCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_rsi_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdRsiCrossoverStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdRsiCrossoverConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdRsiCrossoverConfig", "MacdRsiCrossoverStrategy"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-rsi-crossover")


if __name__ == "__main__":
    unittest.main()
