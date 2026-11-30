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

import strategies.macd_crossover_momentum as package
from strategies.macd_crossover_momentum.strategy import MacdCrossoverMomentumStrategy
from strategies.macd_crossover_momentum.strategy import MacdCrossoverMomentumStrategyConfig
from strategies.macd_crossover_momentum.strategy import _RollingEma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MacdCrossoverMomentumStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.macd_crossover_momentum")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.macd_crossover_momentum")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [MacdCrossoverMomentumStrategyConfig])
        self.assertEqual(strategies, [MacdCrossoverMomentumStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("macd_crossover_momentum", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, MacdCrossoverMomentumStrategy)
        self.assertIs(descriptor.config_cls, MacdCrossoverMomentumStrategyConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = MacdCrossoverMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            target_points=100,
            stop_loss_points=50,
        )

        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.target_points, 100)
        self.assertEqual(config.stop_loss_points, 50)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MacdCrossoverMomentumStrategyConfig, payload["strategy"])

        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length + config.signal_length - 1)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_signal_direction_matches_strict_source_crossings(self) -> None:
        signal = MacdCrossoverMomentumStrategy._signal_direction

        self.assertEqual(
            signal(previous_macd=1.0, previous_signal=1.0, current_macd=1.1, current_signal=1.0),
            1,
        )
        self.assertEqual(
            signal(previous_macd=1.0, previous_signal=1.0, current_macd=0.9, current_signal=1.0),
            -1,
        )
        self.assertEqual(
            signal(previous_macd=1.1, previous_signal=1.0, current_macd=1.2, current_signal=1.0),
            0,
        )
        self.assertEqual(
            signal(previous_macd=None, previous_signal=None, current_macd=1.0, current_signal=0.9),
            0,
        )

    def test_ema_waits_for_a_complete_seed_window(self) -> None:
        average = _RollingEma(3)

        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(4.0), 3.0)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
