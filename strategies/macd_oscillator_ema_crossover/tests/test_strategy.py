from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_oscillator_ema_crossover as strategy_package
from strategies.macd_oscillator_ema_crossover.strategy import MacdOscillatorEmaCrossoverConfig
from strategies.macd_oscillator_ema_crossover.strategy import signal_action


class SignalRulesTest(unittest.TestCase):
    def test_long_signal_requires_every_fmz_condition(self) -> None:
        values = {
            "close": 11.0,
            "previous_close": 10.0,
            "ema": 9.0,
            "previous_ema": 8.0,
            "histogram": 0.2,
            "previous_histogram": -0.1,
            "position": "FLAT",
        }
        self.assertEqual(signal_action(**values), "ENTER_LONG")
        for key, replacement in (
            ("close", 8.0),
            ("previous_close", 12.0),
            ("previous_ema", 10.0),
            ("histogram", 0.0),
            ("previous_histogram", 0.0),
        ):
            candidate = values | {key: replacement}
            self.assertIsNone(signal_action(**candidate), key)

    def test_short_signal_exits_an_existing_long(self) -> None:
        values = {
            "close": 8.0,
            "previous_close": 9.0,
            "ema": 10.0,
            "previous_ema": 11.0,
            "histogram": -0.2,
            "previous_histogram": 0.1,
            "position": "LONG",
        }
        self.assertEqual(signal_action(**values), "EXIT_LONG")
        self.assertIsNone(signal_action(**(values | {"position": "FLAT"})))

    def test_histogram_sign_change_is_strict(self) -> None:
        self.assertIsNone(
            signal_action(
                close=11.0,
                previous_close=10.0,
                ema=9.0,
                previous_ema=8.0,
                histogram=0.1,
                previous_histogram=0.0,
                position="FLAT",
            )
        )


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdOscillatorEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            ema_length=9,
            fast_length=12,
            slow_length=26,
            signal_length=9,
            use_heikin_ashi=False,
            order_quantity=1.0,
            warmup_days=7,
        )
        self.assertEqual(
            (
                config.ema_length,
                config.fast_length,
                config.slow_length,
                config.signal_length,
                config.use_heikin_ashi,
            ),
            (9, 12, 26, 9, False),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdOscillatorEmaCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        required_bars = config.slow_length + config.signal_length
        self.assertGreaterEqual(config.warmup_days * 6, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_oscillator_ema_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdOscillatorEmaCrossover")
        self.assertEqual(descriptor.config_cls.__name__, "MacdOscillatorEmaCrossoverConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdOscillatorEmaCrossover", "MacdOscillatorEmaCrossoverConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-oscillator-ema-crossover")


if __name__ == "__main__":
    unittest.main()
