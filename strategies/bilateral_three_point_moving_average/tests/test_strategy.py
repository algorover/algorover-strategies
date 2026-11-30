from __future__ import annotations

import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bilateral_three_point_moving_average import BilateralThreePointMovingAverageStrategy
from strategies.bilateral_three_point_moving_average import BilateralThreePointMovingAverageStrategyConfig
from strategies.bilateral_three_point_moving_average.strategy import FiniteVolumeSignal


class SignalTest(unittest.TestCase):
    def test_default_threshold_accumulates_positive_directional_volume(self) -> None:
        signal = FiniteVolumeSignal(period=2, factor=0.3)
        positions = [
            signal.update(high=101.0, low=99.0, close=100.0 + index, volume=10.0)
            for index in range(4)
        ]
        self.assertEqual(signal.n_res_values, [50.0, 100.0, 150.0])
        self.assertEqual(positions, [0, 0, 0, 1])

    def test_falling_result_sets_and_preserves_short_position(self) -> None:
        signal = FiniteVolumeSignal(period=2, factor=0.3)
        bars = [
            (101.0, 99.0, 100.0),
            (101.0, 99.0, 99.0),
            (101.0, 99.0, 98.0),
            (101.0, 99.0, 97.0),
            (101.0, 99.0, 97.0),
        ]
        positions = [
            signal.update(high=high, low=low, close=close, volume=10.0)
            for high, low, close in bars
        ]
        self.assertEqual(positions[-2:], [-1, -1])

    def test_zero_money_flow_keeps_recursive_value_and_position(self) -> None:
        signal = FiniteVolumeSignal(period=2, factor=1.0)
        for _ in range(4):
            position = signal.update(high=101.0, low=99.0, close=100.0, volume=10.0)
        self.assertEqual(signal.n_res_values, [0.0, 0.0, 0.0])
        self.assertEqual(position, 0)


class ConfigAndPackageTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = BilateralThreePointMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.00008715,
        )
        self.assertEqual(config.period, 22)
        self.assertEqual(config.factor, 0.3)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = BilateralThreePointMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            signal_bar_spec=strategy["signal_bar_spec"],
            period=strategy["period"],
            factor=strategy["factor"],
            reverse=strategy["reverse"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        self.assertEqual(config.bar_type.spec.timedelta, requested.spec.timedelta)
        self.assertEqual(config.warmup_days, 35)  # Preserve the configured preload; indicators may become ready later.

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.bilateral_three_point_moving_average as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {BilateralThreePointMovingAverageStrategyConfig})
        self.assertEqual(strategy_types, {BilateralThreePointMovingAverageStrategy})

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy(
            "bilateral_three_point_moving_average",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(resolved.strategy_cls, BilateralThreePointMovingAverageStrategy)
        self.assertIs(resolved.config_cls, BilateralThreePointMovingAverageStrategyConfig)

    def _managed_strategy(self):
        config = BilateralThreePointMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=10.0,
            order_fraction=0.00008715,
            max_total_exposure_fraction=0.00008715,
            max_equivalent_leverage=1.0,
        )
        strategy = BilateralThreePointMovingAverageStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.6f}"),
        )
        return strategy

    def test_one_sol_reference_maps_to_managed_notional_and_caps(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.bilateral_three_point_moving_average.strategy.sizing_snapshot",
            return_value=(100000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(87.15)
        self.assertEqual(quantity.as_double(), 1.0)
        for gross, reserved in ((100000.0, 0.0), (0.0, 100000.0)):
            output = StringIO()
            with patch(
                "strategies.bilateral_three_point_moving_average.strategy.sizing_snapshot",
                return_value=(100000.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(87.15))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_reversal_closes_before_deferred_entry(self):
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._close_for_reversal(-1)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, -1)

        not_flat = SimpleNamespace(is_flat=lambda _instrument: False)
        with (
            patch.object(BilateralThreePointMovingAverageStrategy, "portfolio", new_callable=PropertyMock, return_value=not_flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertFalse(strategy._process_pending_side(87.15))
        enter.assert_not_called()

        flat = SimpleNamespace(is_flat=lambda _instrument: True)
        with (
            patch.object(BilateralThreePointMovingAverageStrategy, "portfolio", new_callable=PropertyMock, return_value=flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertTrue(strategy._process_pending_side(87.15))
        enter.assert_called_once_with(-1, 87.15)
        self.assertEqual(strategy._pending_side, 0)


if __name__ == "__main__":
    unittest.main()
