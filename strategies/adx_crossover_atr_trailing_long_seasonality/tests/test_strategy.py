from __future__ import annotations

import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_crossover_atr_trailing_long_seasonality import (
    AdxCrossoverAtrTrailingLongSeasonalityStrategy,
)
from strategies.adx_crossover_atr_trailing_long_seasonality import (
    AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig,
)
from strategies.adx_crossover_atr_trailing_long_seasonality.strategy import IndicatorValues
from strategies.adx_crossover_atr_trailing_long_seasonality.strategy import SignalDecision
from strategies.adx_crossover_atr_trailing_long_seasonality.strategy import SignalEngine
from strategies.adx_crossover_atr_trailing_long_seasonality.strategy import decide_position_action
from strategies.adx_crossover_atr_trailing_long_seasonality.strategy import is_source_season


class StubIndicators:
    """Return deterministic DMI, ADX, and ATR values for signal tests."""

    def __init__(self, values: list[IndicatorValues | None]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> IndicatorValues | None:
        """Return the next predefined indicator tuple."""
        return next(self.values)


class SignalEngineTest(unittest.TestCase):
    def _engine(self, values: list[IndicatorValues | None], seasonality: bool = False) -> SignalEngine:
        engine = SignalEngine(14, 14, 27.0, 14, seasonality)
        engine.indicators = StubIndicators(values)  # type: ignore[assignment]
        return engine

    def test_entry_uses_adx_threshold_crossover_and_positive_di_confirmation(self) -> None:
        engine = self._engine(
            [
                IndicatorValues(30.0, 20.0, 26.0, 2.0),
                IndicatorValues(31.0, 20.0, 28.0, 2.5),
            ]
        )
        occurred_at = datetime(2026, 8, 1, tzinfo=UTC)
        self.assertFalse(engine.update(101.0, 99.0, 100.0, occurred_at).enter_long)
        decision = engine.update(102.0, 100.0, 101.0, occurred_at)
        self.assertTrue(decision.enter_long)
        self.assertEqual(decision.atr, 2.5)

    def test_entry_does_not_use_positive_di_crossover(self) -> None:
        engine = self._engine(
            [
                IndicatorValues(20.0, 30.0, 26.0, 2.0),
                IndicatorValues(31.0, 30.0, 26.5, 2.0),
            ]
        )
        occurred_at = datetime(2026, 1, 10, tzinfo=UTC)
        engine.update(101.0, 99.0, 100.0, occurred_at)
        self.assertFalse(engine.update(102.0, 100.0, 101.0, occurred_at).enter_long)

    def test_optional_seasonality_blocks_dates_outside_literal_ranges(self) -> None:
        engine = self._engine(
            [
                IndicatorValues(30.0, 20.0, 26.0, 2.0),
                IndicatorValues(31.0, 20.0, 28.0, 2.0),
            ],
            seasonality=True,
        )
        engine.update(101.0, 99.0, 100.0, datetime(2026, 8, 1, tzinfo=UTC))
        self.assertFalse(engine.update(102.0, 100.0, 101.0, datetime(2026, 8, 2, tzinfo=UTC)).enter_long)


class SeasonalityTest(unittest.TestCase):
    def test_literal_ranges_include_and_exclude_source_boundaries(self) -> None:
        self.assertTrue(is_source_season(datetime(2026, 2, 15, tzinfo=UTC)))
        self.assertFalse(is_source_season(datetime(2026, 2, 16, tzinfo=UTC)))
        self.assertFalse(is_source_season(datetime(2026, 6, 30, tzinfo=UTC)))
        self.assertTrue(is_source_season(datetime(2026, 12, 27, tzinfo=UTC)))
        self.assertFalse(is_source_season(datetime(2026, 12, 28, tzinfo=UTC)))


class PositionLifecycleTest(unittest.TestCase):
    def test_entry_initializes_source_atr_stop_from_signal_close(self) -> None:
        result = decide_position_action(SignalDecision(True, 2.0), False, 99.0, 100.0, None, 5.5)
        self.assertEqual(result.action, "ENTER")
        self.assertEqual(result.trailing_stop, 89.0)

    def test_trailing_stop_only_moves_up(self) -> None:
        lower = decide_position_action(SignalDecision(False, 3.0), True, 91.0, 100.0, 90.0, 5.5)
        higher = decide_position_action(SignalDecision(False, 2.0), True, 91.0, 105.0, 90.0, 5.5)
        self.assertEqual(lower.trailing_stop, 90.0)
        self.assertEqual(higher.trailing_stop, 94.0)

    def test_prior_trailing_stop_breach_exits_position(self) -> None:
        result = decide_position_action(SignalDecision(False, 2.0), True, 89.5, 105.0, 90.0, 5.5)
        self.assertEqual(result.action, "EXIT")
        self.assertEqual(result.trailing_stop, 90.0)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.adx_threshold, 27.0)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.atr_multiplier, 5.5)
        self.assertFalse(config.enable_seasonality)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source hourly timeframe"):
            AdxCrossoverAtrTrailingLongSeasonalityStrategy(
                AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("adx_crossover_atr_trailing_long_seasonality", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, AdxCrossoverAtrTrailingLongSeasonalityStrategy)
        self.assertIs(descriptor.config_cls, AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig)


if __name__ == "__main__":
    unittest.main()
