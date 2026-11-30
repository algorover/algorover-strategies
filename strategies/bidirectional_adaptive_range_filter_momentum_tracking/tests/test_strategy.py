import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity

from strategies.bidirectional_adaptive_range_filter_momentum_tracking import (
    BidirectionalAdaptiveRangeFilterMomentumTracking,
    BidirectionalAdaptiveRangeFilterMomentumTrackingConfig,
)
from strategies.bidirectional_adaptive_range_filter_momentum_tracking.strategy import (
    _RangeFilterState,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BidirectionalAdaptiveRangeFilterMomentumTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            range_quantity=2.618,
            range_period=14,
            smooth_range=True,
            smoothing_period=27,
            average_filter_changes=True,
            average_samples=2,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.03,
            max_total_exposure_fraction=0.03,
            max_equivalent_leverage=1.0,
        )
        strategy = BidirectionalAdaptiveRangeFilterMomentumTracking(config)
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertEqual(strategy._filter.range_quantity, 2.618)
        self.assertTrue(strategy._filter.smooth_range)
        self.assertTrue(strategy._filter.average_filter_changes)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        config = BidirectionalAdaptiveRangeFilterMomentumTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.smoothing_period)

    def test_filter_signals_alternate_direction(self) -> None:
        state = _RangeFilterState(
            range_quantity=1.0,
            range_period=2,
            smooth_range=False,
            smoothing_period=2,
            average_filter_changes=False,
            average_samples=2,
        )
        signals = [
            result
            for close in (100.0, 90.0, 80.0, 120.0, 130.0, 70.0, 60.0, 140.0)
            if (result := state.update(close)) is not None and any(result)
        ]
        self.assertGreaterEqual(len(signals), 2)
        self.assertNotEqual(signals[0], signals[1])
        self.assertTrue(all(long_signal != short_signal for long_signal, short_signal in signals))

    def test_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "bidirectional_adaptive_range_filter_momentum_tracking",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            BidirectionalAdaptiveRangeFilterMomentumTracking,
        )
        self.assertIs(
            descriptor.config_cls,
            BidirectionalAdaptiveRangeFilterMomentumTrackingConfig,
        )

    def _strategy(self) -> BidirectionalAdaptiveRangeFilterMomentumTracking:
        config = BidirectionalAdaptiveRangeFilterMomentumTrackingConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.03,
            max_total_exposure_fraction=0.03,
            max_equivalent_leverage=1.0,
        )
        instance = BidirectionalAdaptiveRangeFilterMomentumTracking(config)
        instance.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return instance

    def test_v3_sizing_uses_current_equity_and_respects_filled_and_reserved(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with patch(
            "strategies.bidirectional_adaptive_range_filter_momentum_tracking.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 0.15)
        self.assertEqual(
            json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
            "order_sizing.approved",
        )
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.bidirectional_adaptive_range_filter_momentum_tracking.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertEqual(
                json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
                "order_sizing.rejected",
            )

    def test_reversal_closes_reduce_only_then_enters_after_flat(self) -> None:
        strategy = self._strategy()
        strategy._has_pending = lambda: False
        short_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: True,
            is_flat=lambda _instrument: False,
        )
        with (
            patch.object(BidirectionalAdaptiveRangeFilterMomentumTracking, "portfolio", new_callable=PropertyMock, return_value=short_portfolio),
            patch.object(strategy, "cancel_all_orders"),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_submit_entry") as submit,
        ):
            strategy._reverse_to(OrderSide.BUY, 10.0)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            submit.assert_not_called()
            self.assertEqual(strategy._pending_reversal, OrderSide.BUY)

        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
            is_flat=lambda _instrument: True,
        )
        bar = SimpleNamespace(
            bar_type=strategy.config.bar_type,
            close=SimpleNamespace(as_double=lambda: 10.0),
        )
        strategy._filter.update = lambda _close: None
        with (
            patch.object(BidirectionalAdaptiveRangeFilterMomentumTracking, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_submit_entry") as submit,
        ):
            strategy.on_bar(bar)
        submit.assert_called_once_with(OrderSide.BUY, 10.0)
        self.assertIsNone(strategy._pending_reversal)


if __name__ == "__main__":
    unittest.main()
