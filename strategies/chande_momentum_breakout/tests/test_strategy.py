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

import strategies.chande_momentum_breakout as package
from strategies.chande_momentum_breakout.strategy import ChandeMomentumBreakoutStrategy
from strategies.chande_momentum_breakout.strategy import ChandeMomentumBreakoutStrategyConfig
from strategies.chande_momentum_breakout.strategy import ChandeMomentumCrossSignal


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class ChandeMomentumBreakoutStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.chande_momentum_breakout")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.chande_momentum_breakout")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [ChandeMomentumBreakoutStrategyConfig])
        self.assertEqual(strategies, [ChandeMomentumBreakoutStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("chande_momentum_breakout", strategies_root=Path(__file__).parents[2])

        self.assertIs(descriptor.strategy_cls, ChandeMomentumBreakoutStrategy)
        self.assertIs(descriptor.config_cls, ChandeMomentumBreakoutStrategyConfig)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = ChandeMomentumBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertEqual(config.length, 9)
        self.assertEqual(config.buy_line, -80.0)
        self.assertEqual(config.sell_line, 80.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(ChandeMomentumBreakoutStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.sell_line, config.buy_line)
        self.assertGreater(config.warmup_days * 24, config.length + 1)

    def test_signal_matches_cmo_crossing_direction_and_strict_lines(self) -> None:
        signal = ChandeMomentumCrossSignal(length=2, buy_line=-80.0, sell_line=80.0)

        self.assertIsNone(signal.update(10.0))
        self.assertIsNone(signal.update(9.0))
        self.assertEqual(signal.update(8.0), 0)
        self.assertEqual(signal.value, -100.0)
        self.assertEqual(signal.update(9.0), 1)
        self.assertEqual(signal.value, 0.0)
        self.assertEqual(signal.update(10.0), 0)
        self.assertEqual(signal.value, 100.0)
        self.assertEqual(signal.update(9.0), -1)
        self.assertEqual(signal.value, 0.0)

    def test_flat_window_breaks_crossing_continuity_like_undefined_cmo(self) -> None:
        signal = ChandeMomentumCrossSignal(length=1, buy_line=-80.0, sell_line=80.0)

        self.assertIsNone(signal.update(10.0))
        self.assertEqual(signal.update(9.0), 0)
        self.assertEqual(signal.update(9.0), 0)
        self.assertIsNone(signal.value)
        self.assertEqual(signal.update(10.0), 0)

    def test_reset_clears_warmup_and_crossing_state(self) -> None:
        signal = ChandeMomentumCrossSignal(length=1, buy_line=-80.0, sell_line=80.0)
        signal.update(10.0)
        signal.update(9.0)

        signal.reset()

        self.assertIsNone(signal.update(10.0))
        self.assertIsNone(signal.previous_value)
        self.assertIsNone(signal.value)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
