from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.triple_ema_breakout as package
from strategies.triple_ema_breakout.strategy import SignalDirection
from strategies.triple_ema_breakout.strategy import TripleEmaBreakout
from strategies.triple_ema_breakout.strategy import TripleEmaBreakoutConfig
from strategies.triple_ema_breakout.strategy import breakout_direction
from strategies.triple_ema_breakout.strategy import triple_ema_value


class TripleEmaBreakoutTest(unittest.TestCase):
    def test_tema_formula_preserves_source_expression(self) -> None:
        self.assertEqual(triple_ema_value(12.0, 10.0, 9.0), 15.0)

    def test_breakout_direction_preserves_source_comparisons(self) -> None:
        self.assertIs(
            breakout_direction(101.0, 100.0, None),
            SignalDirection.LONG,
        )
        self.assertIs(
            breakout_direction(99.0, 100.0, SignalDirection.LONG),
            SignalDirection.SHORT,
        )
        self.assertIs(
            breakout_direction(100.0, 100.0, SignalDirection.SHORT),
            SignalDirection.SHORT,
        )
        self.assertIsNone(breakout_direction(100.0, 100.0, None))

    def test_reverse_mode_inverts_source_direction(self) -> None:
        self.assertIs(
            breakout_direction(101.0, 100.0, None, reverse=True),
            SignalDirection.SHORT,
        )
        self.assertIs(
            breakout_direction(99.0, 100.0, None, reverse=True),
            SignalDirection.LONG,
        )
        self.assertIs(
            breakout_direction(100.0, 100.0, SignalDirection.LONG, reverse=True),
            SignalDirection.SHORT,
        )

    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = TripleEmaBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            tema_period=26,
            reverse=False,
            warmup_days=120,
        )
        self.assertEqual(config.tema_period, 26)
        self.assertFalse(config.reverse)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        strategy = default["strategy"]
        market = default["backtest"]["markets"][0]

        InstrumentId.from_str(strategy["instrument_id"])
        BarType.from_str(strategy["bar_type"])
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreater(strategy["tema_period"], 0)
        self.assertGreaterEqual(strategy["warmup_days"], strategy["tema_period"] * 3)
        self.assertTrue(marketplace["version"])

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [TripleEmaBreakoutConfig])
        self.assertEqual(concrete_strategies, [TripleEmaBreakout])


if __name__ == "__main__":
    unittest.main()
