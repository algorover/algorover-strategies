from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adaptive_risk_dual_ema_adx import AdaptiveRiskDualEmaAdxStrategy
from strategies.adaptive_risk_dual_ema_adx import AdaptiveRiskDualEmaAdxStrategyConfig
from strategies.adaptive_risk_dual_ema_adx.strategy import DmiValue
from strategies.adaptive_risk_dual_ema_adx.strategy import SignalEngine


class StubDmi:
    """Return deterministic DMI values for focused signal tests."""

    def __init__(self, values: list[DmiValue | None]) -> None:
        self.values = iter(values)

    def update(self, high: float, low: float, close: float) -> DmiValue | None:
        """Return the next predefined DMI value."""
        return next(self.values)


class StubAtr:
    """Return deterministic ATR values for focused bracket tests."""

    def __init__(self, values: list[float | None]) -> None:
        self.values = iter(values)

    def update(self, value: float) -> float | None:
        """Return the next predefined ATR value."""
        return next(self.values)


class SignalEngineTest(unittest.TestCase):
    def _engine(self, dmi_values: list[DmiValue], atr_values: list[float]) -> SignalEngine:
        engine = SignalEngine(2, 4, 25.0, 2, 1.5)
        engine.dmi = StubDmi(dmi_values)  # type: ignore[assignment]
        engine.atr = StubAtr(atr_values)  # type: ignore[assignment]
        return engine

    def test_long_signal_preserves_trend_cross_and_bracket_formula(self) -> None:
        engine = self._engine([DmiValue(30.0, 10.0, 30.0)] * 3, [2.0] * 3)
        engine.update(11.0, 9.0, 10.0)
        engine.update(9.0, 7.0, 8.0)
        decision = engine.update(13.0, 8.0, 12.0)
        self.assertEqual(decision.side, "LONG")
        self.assertEqual(decision.stop_price, 6.0)
        self.assertEqual(decision.target_price, 21.0)

    def test_short_signal_preserves_trend_cross_and_bracket_formula(self) -> None:
        engine = self._engine([DmiValue(10.0, 30.0, 30.0)] * 3, [2.0] * 3)
        engine.update(11.0, 9.0, 10.0)
        engine.update(13.0, 11.0, 12.0)
        decision = engine.update(12.0, 7.0, 8.0)
        self.assertEqual(decision.side, "SHORT")
        self.assertEqual(decision.stop_price, 14.0)
        self.assertEqual(decision.target_price, -1.0)

    def test_adx_and_directional_filters_block_cross(self) -> None:
        engine = self._engine(
            [DmiValue(30.0, 10.0, 20.0), DmiValue(30.0, 10.0, 20.0)],
            [2.0, 2.0],
        )
        engine.update(9.0, 7.0, 8.0)
        self.assertIsNone(engine.update(13.0, 11.0, 12.0).side)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = AdaptiveRiskDualEmaAdxStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.assertEqual(config.fast_ema_period, 50)
        self.assertEqual(config.slow_ema_period, 200)
        self.assertEqual(config.adx_threshold, 25.0)
        self.assertEqual(config.swing_lookback, 5)
        self.assertEqual(config.risk_reward, 1.5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AdaptiveRiskDualEmaAdxStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertGreaterEqual(config.risk_reward, 1.0)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source 3-minute timeframe"):
            AdaptiveRiskDualEmaAdxStrategy(
                AdaptiveRiskDualEmaAdxStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                    initial_capital=10000.0,
                    leverage=1.0,
                    order_fraction=0.3,
                    max_total_exposure_fraction=1.0,
                    max_equivalent_leverage=1.0,
                )
            )

    def test_local_discovery_exposes_exact_classes(self) -> None:
        descriptor = resolve_strategy("adaptive_risk_dual_ema_adx", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, AdaptiveRiskDualEmaAdxStrategy)
        self.assertIs(descriptor.config_cls, AdaptiveRiskDualEmaAdxStrategyConfig)


class BracketUpdateTests(unittest.TestCase):
    def test_only_changed_exit_prices_are_modified(self) -> None:
        for stop_changed, target_changed in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(stop_changed=stop_changed, target_changed=target_changed):
                stop = SimpleNamespace(tags=["STOP_LOSS"], trigger_price=90.0)
                target = SimpleNamespace(tags=["TAKE_PROFIT"], price=120.0)
                strategy = SimpleNamespace(
                    instrument=SimpleNamespace(make_price=lambda value: value),
                    config=SimpleNamespace(instrument_id="SOLUSDT-PERP.BINANCE"),
                    id="test", cache=SimpleNamespace(orders_open=Mock(return_value=[stop, target])),
                    modify_order=Mock(),
                )
                decision = SimpleNamespace(stop_price=91.0 if stop_changed else 90.0,
                                           target_price=121.0 if target_changed else 120.0)
                AdaptiveRiskDualEmaAdxStrategy._update_bracket(strategy, decision)
                self.assertEqual(strategy.modify_order.call_count, int(stop_changed) + int(target_changed))
                if stop_changed:
                    strategy.modify_order.assert_any_call(stop, trigger_price=91.0)
                if target_changed:
                    strategy.modify_order.assert_any_call(target, price=121.0)


if __name__ == "__main__":
    unittest.main()
