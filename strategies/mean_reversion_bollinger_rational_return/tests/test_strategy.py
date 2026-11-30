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

import strategies.mean_reversion_bollinger_rational_return as package
from strategies.mean_reversion_bollinger_rational_return.strategy import MeanReversionBollingerRationalReturnStrategy
from strategies.mean_reversion_bollinger_rational_return.strategy import MeanReversionBollingerRationalReturnStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MeanReversionBollingerRationalReturnStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.mean_reversion_bollinger_rational_return")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.mean_reversion_bollinger_rational_return")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [MeanReversionBollingerRationalReturnStrategyConfig])
        self.assertEqual(concrete_strategies, [MeanReversionBollingerRationalReturnStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("mean_reversion_bollinger_rational_return", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, MeanReversionBollingerRationalReturnStrategy)
        self.assertIs(descriptor.config_cls, MeanReversionBollingerRationalReturnStrategyConfig)

    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = MeanReversionBollingerRationalReturnStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            length=20,
            multiplier=2.0,
            deviation_threshold_pct=3.5,
            equity_percent=200.0,
            warmup_days=2,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 2.0)
        self.assertEqual(config.deviation_threshold_pct, 3.5)
        self.assertEqual(config.equity_percent, 200.0)
        self.assertTrue(str(config.bar_type).endswith("2-HOUR-LAST-EXTERNAL"))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MeanReversionBollingerRationalReturnStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.length)
        self.assertFalse(payload["backtest"]["download"])

    def test_large_deviation_sets_gate_and_blocks_band_break(self) -> None:
        state, direction = MeanReversionBollingerRationalReturnStrategy._next_signal(
            is_outside=False,
            close=104.0,
            basis=100.0,
            upper=103.0,
            lower=97.0,
            deviation_threshold_pct=3.5,
        )

        self.assertTrue(state)
        self.assertEqual(direction, 0)

    def test_return_inside_bands_clears_gate_without_entry(self) -> None:
        state, direction = MeanReversionBollingerRationalReturnStrategy._next_signal(
            is_outside=True,
            close=101.0,
            basis=100.0,
            upper=103.0,
            lower=97.0,
            deviation_threshold_pct=3.5,
        )

        self.assertFalse(state)
        self.assertEqual(direction, 0)

    def test_eligible_upper_break_signals_long(self) -> None:
        state, direction = MeanReversionBollingerRationalReturnStrategy._next_signal(
            is_outside=False,
            close=103.0,
            basis=100.0,
            upper=102.5,
            lower=97.5,
            deviation_threshold_pct=3.5,
        )

        self.assertFalse(state)
        self.assertEqual(direction, 1)

    def test_eligible_lower_break_signals_short(self) -> None:
        state, direction = MeanReversionBollingerRationalReturnStrategy._next_signal(
            is_outside=False,
            close=97.0,
            basis=100.0,
            upper=102.5,
            lower=97.5,
            deviation_threshold_pct=3.5,
        )

        self.assertFalse(state)
        self.assertEqual(direction, -1)

    def test_equity_percent_converts_to_base_quantity(self) -> None:
        quantity = MeanReversionBollingerRationalReturnStrategy._target_base_quantity(
            equity=100_000.0,
            equity_percent=200.0,
            close=50_000.0,
        )

        self.assertEqual(quantity, 4.0)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
