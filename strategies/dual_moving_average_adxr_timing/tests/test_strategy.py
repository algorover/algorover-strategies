from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_adxr_timing import DualMovingAverageAdxrTimingStrategy
from strategies.dual_moving_average_adxr_timing import DualMovingAverageAdxrTimingStrategyConfig
from strategies.dual_moving_average_adxr_timing.strategy import PineAdxr
from strategies.dual_moving_average_adxr_timing.strategy import SignalEngine


class StubAdxr:
    """Return deterministic ADXR values for focused signal tests."""

    def __init__(self, values: list[float | None]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the next predefined ADXR value."""
        return next(self.values)


class SignalEngineTest(unittest.TestCase):
    def _engine(self, values: list[float | None], reverse: bool = False) -> SignalEngine:
        engine = SignalEngine(14, 14, 14, 13.0, 45.0, reverse)
        engine.adxr = StubAdxr(values)  # type: ignore[assignment]
        return engine

    def test_matching_positive_stances_enter_long(self) -> None:
        engine = self._engine([None, None, 12.0])
        self.assertEqual(engine.update(6.0, 4.0, 5.0), "EXIT")
        self.assertEqual(engine.update(11.0, 9.0, 10.0), "EXIT")
        self.assertEqual(engine.update(12.0, 10.0, 11.0), "LONG")

    def test_matching_negative_stances_enter_short(self) -> None:
        engine = self._engine([None, 46.0])
        self.assertEqual(engine.update(10.0, 8.0, 9.0), "EXIT")
        self.assertEqual(engine.update(12.0, 10.0, 11.0), "SHORT")

    def test_adxr_stance_persists_between_strict_thresholds(self) -> None:
        engine = self._engine([None, None, 12.0, 30.0])
        engine.update(6.0, 4.0, 5.0)
        engine.update(11.0, 9.0, 10.0)
        self.assertEqual(engine.update(12.0, 10.0, 11.0), "LONG")
        self.assertEqual(engine.update(13.0, 11.0, 12.0), "LONG")

    def test_mismatched_stances_exit_and_reverse_flips_direction(self) -> None:
        normal = self._engine([None, None, 46.0])
        normal.update(6.0, 4.0, 5.0)
        normal.update(11.0, 9.0, 10.0)
        self.assertEqual(normal.update(12.0, 10.0, 11.0), "EXIT")
        reversed_engine = self._engine([None, None, 12.0], reverse=True)
        reversed_engine.update(6.0, 4.0, 5.0)
        reversed_engine.update(11.0, 9.0, 10.0)
        self.assertEqual(reversed_engine.update(12.0, 10.0, 11.0), "SHORT")

    def test_default_adxr_warmup_fits_four_days_of_two_hour_bars(self) -> None:
        adxr = PineAdxr(14, 14)
        values = [adxr.update(101.0 + index, 99.0 + index, 100.0 + index) for index in range(42)]
        self.assertTrue(all(value is None for value in values[:41]))
        self.assertIsNotNone(values[41])


class StrategyContractTest(unittest.TestCase):
    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = DualMovingAverageAdxrTimingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ema_length, 14)
        self.assertEqual(config.adx_length, 14)
        self.assertEqual(config.adxr_length, 14)
        self.assertEqual(config.signal_low, 13.0)
        self.assertEqual(config.signal_high, 45.0)
        self.assertFalse(config.reverse)
        self.assertEqual((config.trade_start_day, config.trade_start_month, config.trade_start_year), (1, 1, 2005))
        self.assertEqual(config.quantity, 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualMovingAverageAdxrTimingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        self.assertLess(config.signal_low, config.signal_high)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source two-hour timeframe"):
            DualMovingAverageAdxrTimingStrategy(
                DualMovingAverageAdxrTimingStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_adxr_timing", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DualMovingAverageAdxrTimingStrategy)
        self.assertIs(descriptor.config_cls, DualMovingAverageAdxrTimingStrategyConfig)


if __name__ == "__main__":
    unittest.main()
