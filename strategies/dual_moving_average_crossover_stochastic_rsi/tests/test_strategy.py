from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dual_moving_average_crossover_stochastic_rsi.strategy import (
    DualMovingAverageCrossoverStochasticRsi,
)
from strategies.dual_moving_average_crossover_stochastic_rsi.strategy import (
    DualMovingAverageCrossoverStochasticRsiConfig,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])



class StrategyTests(unittest.TestCase):
    def make_config(self, **overrides) -> DualMovingAverageCrossoverStochasticRsiConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return DualMovingAverageCrossoverStochasticRsiConfig(**values)

    def test_source_defaults_from_explicit_config(self) -> None:
        config = self.make_config()
        self.assertEqual(config.short_sma_period, 21)
        self.assertEqual(config.long_sma_period, 55)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.smooth_k, 3)
        self.assertEqual(config.smooth_d, 3)
        self.assertEqual(config.oversold_level, 20.0)
        self.assertEqual(config.overbought_level, 80.0)

    def test_entry_preserves_long_only_source_signal(self) -> None:
        strategy = DualMovingAverageCrossoverStochasticRsi(self.make_config())
        signal = strategy._signal(
            short_sma=101.0,
            long_sma=100.0,
            previous_k=10.0,
            previous_d=12.0,
            current_k=15.0,
            current_d=14.0,
        )
        self.assertEqual(signal, 1)

    def test_entry_requires_uptrend_and_oversold_cross(self) -> None:
        strategy = DualMovingAverageCrossoverStochasticRsi(self.make_config())
        no_trend = strategy._signal(
            short_sma=99.0,
            long_sma=100.0,
            previous_k=10.0,
            previous_d=12.0,
            current_k=15.0,
            current_d=14.0,
        )
        not_oversold = strategy._signal(
            short_sma=101.0,
            long_sma=100.0,
            previous_k=19.0,
            previous_d=21.0,
            current_k=25.0,
            current_d=20.0,
        )
        self.assertEqual(no_trend, 0)
        self.assertEqual(not_oversold, 0)

    def test_exit_preserves_overbought_cross_under(self) -> None:
        strategy = DualMovingAverageCrossoverStochasticRsi(self.make_config())
        signal = strategy._signal(
            short_sma=99.0,
            long_sma=100.0,
            previous_k=90.0,
            previous_d=88.0,
            current_k=84.0,
            current_d=86.0,
        )
        self.assertEqual(signal, -1)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualMovingAverageCrossoverStochasticRsiConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.short_sma_period, config.long_sma_period)
        self.assertLess(config.oversold_level, config.overbought_level)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_crossover_stochastic_rsi")
        self.assertIs(descriptor.strategy_cls, DualMovingAverageCrossoverStochasticRsi)
        self.assertIs(descriptor.config_cls, DualMovingAverageCrossoverStochasticRsiConfig)


if __name__ == "__main__":
    unittest.main()
