from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
import strategies.directional_movement_index as strategy_package
from strategies.directional_movement_index import DirectionalMovementIndexStrategy
from strategies.directional_movement_index import DirectionalMovementIndexStrategyConfig
from strategies.directional_movement_index.strategy import DmiSignalEngine


class StubDmi:
    """Return deterministic DMI tuples for focused transition tests."""

    def __init__(self, values: list[tuple[float, float, float]]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float]:
        """Return the next predefined ``(plus_di, minus_di, adx)`` tuple."""
        return next(self.values)


class SignalEngineTest(unittest.TestCase):
    def _actions(self, values: list[tuple[float, float, float]]) -> list[str | None]:
        engine = DmiSignalEngine(adx_smoothing=14, di_length=7, consolidation_adx=25.0)
        engine.dmi = StubDmi(values)  # type: ignore[assignment]
        return [engine.update(11.0, 9.0, 10.0) for _ in values]

    def test_enters_only_when_strong_up_state_becomes_true(self) -> None:
        actions = self._actions(
            [
                (30.0, 10.0, 25.0),
                (30.0, 10.0, 26.0),
                (31.0, 9.0, 27.0),
            ]
        )
        self.assertEqual(actions, [None, "ENTER_LONG", None])

    def test_exits_when_adx_returns_to_threshold(self) -> None:
        actions = self._actions([(30.0, 10.0, 26.0), (30.0, 10.0, 25.0)])
        self.assertEqual(actions, ["ENTER_LONG", "EXIT_LONG"])

    def test_exits_when_direction_is_no_longer_positive(self) -> None:
        actions = self._actions([(30.0, 10.0, 26.0), (10.0, 30.0, 26.0)])
        self.assertEqual(actions, ["ENTER_LONG", "EXIT_LONG"])


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DirectionalMovementIndexStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.di_length, 7)
        self.assertEqual(config.consolidation_adx, 25.0)
        self.assertEqual(config.order_fraction, 1.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DirectionalMovementIndexStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            adx_smoothing=strategy_values["adx_smoothing"],
            di_length=strategy_values["di_length"],
            consolidation_adx=strategy_values["consolidation_adx"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source thirty-minute timeframe"):
            DirectionalMovementIndexStrategy(
                DirectionalMovementIndexStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exposes_exactly_one_concrete_config_and_strategy(self) -> None:
        classes = [member for _, member in inspect.getmembers(strategy_package, inspect.isclass)]
        config_classes = [member for member in classes if issubclass(member, StrategyConfig)]
        strategy_classes = [member for member in classes if issubclass(member, Strategy)]
        self.assertEqual(config_classes, [DirectionalMovementIndexStrategyConfig])
        self.assertEqual(strategy_classes, [DirectionalMovementIndexStrategy])

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("directional_movement_index", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DirectionalMovementIndexStrategy)
        self.assertIs(descriptor.config_cls, DirectionalMovementIndexStrategyConfig)


if __name__ == "__main__":
    unittest.main()
