from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_crossover_trend_strategy import AdxCrossoverTrendStrategy
from strategies.adx_crossover_trend_strategy import AdxCrossoverTrendStrategyConfig
from strategies.adx_crossover_trend_strategy.strategy import SignalDecision
from strategies.adx_crossover_trend_strategy.strategy import SignalEngine
from strategies.adx_crossover_trend_strategy.strategy import decide_position_action


class StubAdx:
    """Return deterministic positive-DI and ADX values for signal tests."""

    def __init__(self, values: list[tuple[float, float] | None]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        """Return the next predefined ``(plus_di, adx)`` value."""
        return next(self.values)


class SignalEngineTest(unittest.TestCase):
    def _engine(self, values: list[tuple[float, float] | None]) -> SignalEngine:
        engine = SignalEngine(11, 30.0, 2, 3)
        engine.adx = StubAdx(values)  # type: ignore[assignment]
        return engine

    def test_long_entry_requires_cross_threshold_and_ema_filter(self) -> None:
        engine = self._engine([(10.0, 20.0), (25.0, 20.0)])
        first = engine.update(11.0, 9.0, 10.0)
        second = engine.update(13.0, 11.0, 12.0)
        self.assertFalse(first.enter_long)
        self.assertTrue(second.enter_long)
        self.assertTrue(second.bullish_cross)
        self.assertFalse(second.exit_cross)

    def test_bullish_cross_remains_available_for_source_add_condition(self) -> None:
        engine = self._engine([(10.0, 20.0), (35.0, 32.0)])
        engine.update(11.0, 9.0, 10.0)
        decision = engine.update(9.0, 7.0, 8.0)
        self.assertFalse(decision.enter_long)
        self.assertTrue(decision.bullish_cross)

    def test_exit_requires_bearish_cross_above_threshold(self) -> None:
        engine = self._engine([(40.0, 35.0), (30.0, 35.0)])
        engine.update(11.0, 9.0, 10.0)
        decision = engine.update(11.0, 9.0, 10.0)
        self.assertTrue(decision.exit_cross)


class PositionLifecycleTest(unittest.TestCase):
    def test_flat_position_enters_only_on_filtered_long_signal(self) -> None:
        decision = SignalDecision(True, True, False)
        self.assertEqual(decide_position_action(decision, 100.0, None, 0.0, 8.0, 3), "ENTER")

    def test_add_requires_below_average_cross_and_available_pyramid(self) -> None:
        decision = SignalDecision(False, True, False)
        self.assertEqual(decide_position_action(decision, 99.0, 100.0, 1.0, 8.0, 3), "ADD")
        self.assertIsNone(decide_position_action(decision, 99.0, 100.0, 3.0, 8.0, 3))

    def test_close_below_average_price_stop_exits_all(self) -> None:
        decision = SignalDecision(False, False, False)
        self.assertEqual(decide_position_action(decision, 91.99, 100.0, 2.0, 8.0, 3), "EXIT")
        self.assertIsNone(decide_position_action(decision, 92.0, 100.0, 2.0, 8.0, 3))

    def test_indicator_exit_has_priority_over_add(self) -> None:
        decision = SignalDecision(False, True, True)
        self.assertEqual(decide_position_action(decision, 99.0, 100.0, 1.0, 8.0, 3), "EXIT")


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = AdxCrossoverTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_length, 11)
        self.assertEqual(config.threshold, 30.0)
        self.assertEqual(config.fast_ema_period, 13)
        self.assertEqual(config.slow_ema_period, 55)
        self.assertEqual(config.stop_loss_pct, 8.0)
        self.assertEqual(config.order_fraction, 0.10)
        self.assertEqual(config.max_entries, 3)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AdxCrossoverTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source daily timeframe"):
            AdxCrossoverTrendStrategy(
                AdxCrossoverTrendStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("adx_crossover_trend_strategy", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, AdxCrossoverTrendStrategy)
        self.assertIs(descriptor.config_cls, AdxCrossoverTrendStrategyConfig)


if __name__ == "__main__":
    unittest.main()
