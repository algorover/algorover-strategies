from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_momentum_oscillator as package
from strategies.dynamic_momentum_oscillator.strategy import DynamicMomentumOscillatorStrategy
from strategies.dynamic_momentum_oscillator.strategy import DynamicMomentumOscillatorStrategyConfig
from strategies.dynamic_momentum_oscillator.strategy import DynamoSignalState


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicMomentumOscillatorStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dynamic_momentum_oscillator")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.dynamic_momentum_oscillator")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [DynamicMomentumOscillatorStrategyConfig])
        self.assertEqual(strategies, [DynamicMomentumOscillatorStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_momentum_oscillator", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DynamicMomentumOscillatorStrategy)
        self.assertIs(descriptor.config_cls, DynamicMomentumOscillatorStrategyConfig)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicMomentumOscillatorStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.oscillator_length, 10)
        self.assertEqual(config.moving_average_length, 20)
        self.assertEqual(config.high_band, 77.0)
        self.assertEqual(config.low_band, 23.0)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(
            DynamicMomentumOscillatorStrategyConfig,
            payload["strategy"],
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, config.oscillator_length * 2 + config.moving_average_length)
        self.assertGreater(config.high_band, config.low_band)

    def test_signal_uses_nested_averages_running_extrema_and_strict_bands(self) -> None:
        signal = DynamoSignalState(
            oscillator_length=2,
            moving_average_length=2,
            high_band=60.0,
            low_band=40.0,
            reverse=False,
        )

        self.assertIsNone(signal.update(2.0, 0.0, 1.0))
        self.assertIsNone(signal.update(3.0, 1.0, 3.0))
        self.assertIsNone(signal.update(4.0, 2.0, 4.0))
        self.assertEqual(signal.update(5.0, 3.0, 5.0), 1)
        self.assertAlmostEqual(signal.lowest_average, 100.0)
        self.assertAlmostEqual(signal.highest_average, 100.0)
        self.assertAlmostEqual(signal.value, 100.0)

    def test_direction_persists_between_thresholds_and_reverse_flips_it(self) -> None:
        signal = DynamoSignalState(1, 1, 77.0, 23.0, False)

        self.assertEqual(signal.update(100.0, 0.0, 100.0), 1)
        signal.high_band = 101.0
        signal.low_band = -1.0
        self.assertEqual(signal.update(100.0, 0.0, 50.0), 1)

        reversed_signal = DynamoSignalState(1, 1, 77.0, 23.0, True)
        self.assertEqual(reversed_signal.update(100.0, 0.0, 100.0), -1)

    def test_marketplace_declares_a_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
