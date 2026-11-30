from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_support_resistance_sma_crossover import DynamicSupportResistanceSmaCrossover
from strategies.dynamic_support_resistance_sma_crossover import DynamicSupportResistanceSmaCrossoverConfig
from strategies.dynamic_support_resistance_sma_crossover.strategy import SmaSignalEngine


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalEngineTest(unittest.TestCase):
    def test_bullish_cross_requires_breakout_and_retest(self) -> None:
        engine = SmaSignalEngine(2, 3, 2, 3, 2.0)
        self.assertIsNone(engine.update(10.2, 9.8, 10.0))
        self.assertIsNone(engine.update(1.2, 0.8, 1.0))
        first_ready = engine.update(5.2, 4.8, 5.0)
        decision = engine.update(6.2, 5.8, 6.0)
        self.assertIsNotNone(first_ready)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.side, OrderSide.BUY)
        self.assertEqual(decision.long_stop, 0.8)
        self.assertEqual(decision.long_take_profit, 16.4)

    def test_bearish_cross_requires_breakdown_and_retest(self) -> None:
        engine = SmaSignalEngine(2, 3, 2, 3, 2.0)
        engine.update(1.2, 0.8, 1.0)
        engine.update(10.2, 9.8, 10.0)
        engine.update(6.2, 5.8, 6.0)
        decision = engine.update(5.2, 4.8, 5.0)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.side, OrderSide.SELL)
        self.assertEqual(decision.short_stop, 10.2)
        self.assertAlmostEqual(decision.short_take_profit, -5.4)

    def test_cross_without_retest_does_not_enter(self) -> None:
        engine = SmaSignalEngine(2, 3, 2, 3, 2.0)
        engine.update(10.2, 9.8, 10.0)
        engine.update(1.2, 0.8, 1.0)
        engine.update(5.2, 3.8, 5.0)
        decision = engine.update(6.2, 5.8, 6.0)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIsNone(decision.side)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DynamicSupportResistanceSmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_period, 10)
        self.assertEqual(config.slow_period, 20)
        self.assertEqual(config.confirmation_lookback, 3)
        self.assertEqual(config.stop_lookback, 10)
        self.assertEqual(config.risk_reward_ratio, 2.0)
        self.assertEqual(config.order_fraction, 0.01)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicSupportResistanceSmaCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period + config.confirmation_lookback - 1)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            DynamicSupportResistanceSmaCrossover(
                DynamicSupportResistanceSmaCrossoverConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("dynamic_support_resistance_sma_crossover")
        self.assertIs(descriptor.strategy_cls, DynamicSupportResistanceSmaCrossover)
        self.assertIs(descriptor.config_cls, DynamicSupportResistanceSmaCrossoverConfig)


if __name__ == "__main__":
    unittest.main()
