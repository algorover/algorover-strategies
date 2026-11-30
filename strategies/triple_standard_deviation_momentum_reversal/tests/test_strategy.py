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

import strategies.triple_standard_deviation_momentum_reversal as package
from strategies.triple_standard_deviation_momentum_reversal.strategy import TripleStandardDeviationMomentumReversalStrategy
from strategies.triple_standard_deviation_momentum_reversal.strategy import TripleStandardDeviationMomentumReversalStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class TripleStandardDeviationMomentumReversalStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.triple_standard_deviation_momentum_reversal")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.triple_standard_deviation_momentum_reversal")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [TripleStandardDeviationMomentumReversalStrategyConfig])
        self.assertEqual(concrete_strategies, [TripleStandardDeviationMomentumReversalStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("triple_standard_deviation_momentum_reversal", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, TripleStandardDeviationMomentumReversalStrategy)
        self.assertIs(descriptor.config_cls, TripleStandardDeviationMomentumReversalStrategyConfig)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = TripleStandardDeviationMomentumReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=20,
            multiplier=3.0,
            warmup_days=20,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(
            TripleStandardDeviationMomentumReversalStrategyConfig,
            payload["strategy"],
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.length)
        self.assertFalse(payload["backtest"]["download"])

    def test_lower_band_crossover_enters_long(self) -> None:
        signals = TripleStandardDeviationMomentumReversalStrategy._signals(
            previous_close=89.0,
            close=92.0,
            previous_upper=110.0,
            upper=111.0,
            previous_lower=90.0,
            lower=91.0,
        )

        self.assertEqual(signals, (True, False))

    def test_upper_band_crossunder_exits_long(self) -> None:
        signals = TripleStandardDeviationMomentumReversalStrategy._signals(
            previous_close=111.0,
            close=108.0,
            previous_upper=110.0,
            upper=109.0,
            previous_lower=90.0,
            lower=91.0,
        )

        self.assertEqual(signals, (False, True))

    def test_no_cross_has_no_signal(self) -> None:
        signals = TripleStandardDeviationMomentumReversalStrategy._signals(
            previous_close=100.0,
            close=101.0,
            previous_upper=110.0,
            upper=111.0,
            previous_lower=90.0,
            lower=91.0,
        )

        self.assertEqual(signals, (False, False))

    def test_marketplace_keeps_assigned_identity(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertEqual(marketplace["slug"], "triple-standard-deviation-momentum-reversal")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
