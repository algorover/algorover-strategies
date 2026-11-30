from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_crossover_oscillation_tracking import (
    DualEmaCrossoverOscillationTrackingStrategy,
)
from strategies.dual_ema_crossover_oscillation_tracking import (
    DualEmaCrossoverOscillationTrackingStrategyConfig,
)
from strategies.dual_ema_crossover_oscillation_tracking.strategy import SignalEngine


class StubEma:
    """Return deterministic EMA values for focused signal tests."""

    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def update(self, value: float) -> float:
        """Return the next predefined EMA value."""
        return next(self.values)


class StubAdx:
    """Return deterministic ADX values for focused signal tests."""

    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> float:
        """Return the next predefined ADX value."""
        return next(self.values)


class SignalEngineTest(unittest.TestCase):
    def _engine(self, ema_values: list[float], adx_values: list[float]) -> SignalEngine:
        engine = SignalEngine(adx_period=14, adx_min=30.0, ema_length=20, high_period=4)
        engine.ema = StubEma(ema_values)  # type: ignore[assignment]
        engine.adx = StubAdx(adx_values)  # type: ignore[assignment]
        return engine

    def test_rising_ema_creates_long_stop_entry_and_fixed_bracket(self) -> None:
        engine = self._engine([10.0, 11.0, 12.0, 13.0, 14.0], [40.0] * 5)
        bars = [
            (11.0, 10.0),
            (15.0, 11.5),
            (14.0, 12.5),
            (13.8, 13.1),
            (14.5, 13.5),
        ]
        result = None
        for high, low in bars:
            result = engine.update(high, low, (high + low) / 2.0)
        assert result is not None and result.setup is not None
        self.assertEqual(result.setup.side, "LONG")
        self.assertEqual(result.setup.entry_price, 14.5)
        self.assertEqual(result.setup.take_profit, 15.0)
        self.assertEqual(result.setup.stop_loss, 13.5)

    def test_falling_ema_creates_short_stop_entry_and_fixed_bracket(self) -> None:
        engine = self._engine([15.0, 14.0, 13.0, 12.0, 11.0], [40.0] * 5)
        bars = [
            (15.0, 14.0),
            (13.5, 10.0),
            (12.5, 11.0),
            (11.9, 10.5),
            (11.5, 10.5),
        ]
        result = None
        for high, low in bars:
            result = engine.update(high, low, (high + low) / 2.0)
        assert result is not None and result.setup is not None
        self.assertEqual(result.setup.side, "SHORT")
        self.assertEqual(result.setup.entry_price, 10.5)
        self.assertEqual(result.setup.take_profit, 10.0)
        self.assertEqual(result.setup.stop_loss, 11.5)

    def test_adx_threshold_is_strict_and_cancels_both_entries(self) -> None:
        engine = self._engine([10.0], [30.0])
        result = engine.update(11.0, 9.0, 10.0)
        self.assertTrue(result.cancel_long)
        self.assertTrue(result.cancel_short)
        self.assertIsNone(result.setup)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DualEmaCrossoverOscillationTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_period, 14)
        self.assertEqual(config.adx_min, 30.0)
        self.assertEqual(config.ema_length, 20)
        self.assertEqual(config.high_period, 20)
        self.assertEqual(config.allocation_pct, 100.0)
        self.assertEqual(config.warmup_days, 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DualEmaCrossoverOscillationTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            adx_period=values["adx_period"],
            adx_min=values["adx_min"],
            ema_length=values["ema_length"],
            high_period=values["high_period"],
            allocation_pct=values["allocation_pct"],
            warmup_days=values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        required_bars = max(config.ema_length + config.high_period, 2 * config.adx_period)
        self.assertGreaterEqual(config.warmup_days * 24 * 12, required_bars)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source five-minute timeframe"):
            DualEmaCrossoverOscillationTrackingStrategy(
                DualEmaCrossoverOscillationTrackingStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("dual_ema_crossover_oscillation_tracking", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DualEmaCrossoverOscillationTrackingStrategy)
        self.assertIs(descriptor.config_cls, DualEmaCrossoverOscillationTrackingStrategyConfig)


if __name__ == "__main__":
    unittest.main()
