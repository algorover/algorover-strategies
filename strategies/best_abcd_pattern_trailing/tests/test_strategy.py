from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.best_abcd_pattern_trailing.strategy import AbcdDetector
from strategies.best_abcd_pattern_trailing.strategy import BestAbcdPatternTrailing
from strategies.best_abcd_pattern_trailing.strategy import BestAbcdPatternTrailingConfig
from strategies.best_abcd_pattern_trailing.strategy import TrailingState
from strategies.best_abcd_pattern_trailing.strategy import abcd_direction
from strategies.best_abcd_pattern_trailing.strategy import detect_fractals
from strategies.best_abcd_pattern_trailing.strategy import update_trailing_exit


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def source_default_config() -> BestAbcdPatternTrailingConfig:
    """Construct the exact representable FMZ source defaults."""
    return BestAbcdPatternTrailingConfig(
        instrument_id=INSTRUMENT,
        bar_type=BAR_TYPE,
        filter_bw=False,
        use_stop_loss=True,
        stop_trail_pct=3.0,
        use_stop_trigger=True,
        stop_trigger_pct=2.0,
        use_take_profit=True,
        profit_trail_pct=1.0,
        use_take_profit_trigger=True,
        take_profit_trigger_pct=3.0,
        initial_capital=100000.0,
        leverage=1.0,
        order_fraction=0.3,
        max_total_exposure_fraction=0.3,
        max_equivalent_leverage=1.0,
        warmup_days=30,
    )


class BestAbcdPatternTrailingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = source_default_config()
        strategy = BestAbcdPatternTrailing(config)
        self.assertFalse(config.filter_bw)
        self.assertTrue(config.use_stop_loss)
        self.assertEqual(config.stop_trail_pct, 3.0)
        self.assertEqual(config.stop_trigger_pct, 2.0)
        self.assertTrue(config.use_take_profit)
        self.assertEqual(config.profit_trail_pct, 1.0)
        self.assertEqual(config.take_profit_trigger_pct, 3.0)
        self.assertIsInstance(strategy, BestAbcdPatternTrailing)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = BestAbcdPatternTrailingConfig(**strategy_values)
        BestAbcdPatternTrailing(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, 1.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "best_abcd_pattern_trailing",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BestAbcdPatternTrailing)
        self.assertIs(descriptor.config_cls, BestAbcdPatternTrailingConfig)

    def test_regular_and_bill_williams_fractals(self) -> None:
        highs = (1.0, 2.0, 4.0, 3.0, 2.0)
        lows = (5.0, 4.0, 1.0, 2.0, 3.0)
        self.assertEqual(detect_fractals(highs, lows, regular=True), (True, True))
        plateau_highs = (1.0, 4.0, 4.0, 4.0, 2.0)
        plateau_lows = (5.0, 1.0, 1.0, 1.0, 3.0)
        self.assertEqual(detect_fractals(plateau_highs, plateau_lows, regular=False), (True, True))
        self.assertEqual(detect_fractals(plateau_highs, plateau_lows, regular=True), (False, False))

    def test_abcd_direction_preserves_ratios_and_direction(self) -> None:
        self.assertEqual(abcd_direction((80.0, 100.0, 120.0, 110.0, 95.0)), "LONG")
        self.assertEqual(abcd_direction((140.0, 120.0, 100.0, 110.0, 125.0)), "SHORT")
        self.assertIsNone(abcd_direction((80.0, 100.0, 120.0, 119.0, 118.0)))

    def test_detector_emits_only_pattern_edge(self) -> None:
        detector = AbcdDetector(regular_fractals=False)
        detector.pivots.extend((80.0, 100.0, 120.0, 110.0, 95.0))
        detector.highs.extend((100.0, 100.0, 100.0, 100.0))
        detector.lows.extend((90.0, 90.0, 90.0, 90.0))
        self.assertEqual(detector.update(100.0, 90.0), "LONG")
        self.assertIsNone(detector.update(100.0, 90.0))

    def test_long_stop_waits_for_trigger_then_crosses_previous_trail(self) -> None:
        state = TrailingState()
        state.start_trend("LONG", 100.0)
        first_exit = update_trailing_exit(
            state,
            high=101.0,
            low=99.0,
            use_stop_loss=True,
            stop_trail_pct=3.0,
            use_stop_trigger=True,
            stop_trigger_pct=2.0,
            use_take_profit=False,
            profit_trail_pct=1.0,
            use_take_profit_trigger=True,
            take_profit_trigger_pct=3.0,
        )
        self.assertFalse(first_exit)
        self.assertFalse(state.stop_triggered)
        update_trailing_exit(
            state,
            high=103.0,
            low=101.0,
            use_stop_loss=True,
            stop_trail_pct=3.0,
            use_stop_trigger=True,
            stop_trigger_pct=2.0,
            use_take_profit=False,
            profit_trail_pct=1.0,
            use_take_profit_trigger=True,
            take_profit_trigger_pct=3.0,
        )
        self.assertTrue(state.stop_triggered)
        self.assertTrue(
            update_trailing_exit(
                state,
                high=101.0,
                low=97.0,
                use_stop_loss=True,
                stop_trail_pct=3.0,
                use_stop_trigger=True,
                stop_trigger_pct=2.0,
                use_take_profit=False,
                profit_trail_pct=1.0,
                use_take_profit_trigger=True,
                take_profit_trigger_pct=3.0,
            ),
        )

    def test_take_profit_preserves_source_gap_cross_formula(self) -> None:
        state = TrailingState()
        state.start_trend("LONG", 100.0)
        update_trailing_exit(
            state,
            high=103.0,
            low=100.0,
            use_stop_loss=False,
            stop_trail_pct=3.0,
            use_stop_trigger=True,
            stop_trigger_pct=2.0,
            use_take_profit=True,
            profit_trail_pct=1.0,
            use_take_profit_trigger=True,
            take_profit_trigger_pct=3.0,
        )
        self.assertTrue(state.profit_triggered)
        self.assertTrue(
            update_trailing_exit(
                state,
                high=105.0,
                low=103.0,
                use_stop_loss=False,
                stop_trail_pct=3.0,
                use_stop_trigger=True,
                stop_trigger_pct=2.0,
                use_take_profit=True,
                profit_trail_pct=1.0,
                use_take_profit_trigger=True,
                take_profit_trigger_pct=3.0,
            ),
        )

    def test_same_side_signal_keeps_trailing_state(self) -> None:
        strategy = BestAbcdPatternTrailing(source_default_config())
        strategy.trailing.start_trend("LONG", 100.0)
        strategy.trailing.stop_triggered = True
        strategy.trailing.previous_stop = 98.0
        strategy.detector.update = lambda _high, _low: "LONG"  # type: ignore[method-assign]

        class PriceValue:
            def __init__(self, value: float) -> None:
                self.value = value

            def as_double(self) -> float:
                return self.value

        class TestBar:
            high = PriceValue(104.0)
            low = PriceValue(102.0)
            close = PriceValue(103.0)

        strategy._update_signal_state(TestBar())  # type: ignore[arg-type]
        self.assertTrue(strategy.trailing.stop_triggered)
        self.assertGreaterEqual(strategy.trailing.previous_stop or 0.0, 98.0)
        self.assertEqual(strategy.trailing.entry_price, 103.0)

    def _managed_strategy(self) -> BestAbcdPatternTrailing:
        strategy = BestAbcdPatternTrailing(source_default_config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_rejects_filled_and_reserved_exposure(self) -> None:
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with patch(
                "strategies.best_abcd_pattern_trailing.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["event"], "order_sizing.rejected")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_managed_flat_sizing_uses_current_equity_and_contract_multiplier(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.best_abcd_pattern_trailing.strategy.sizing_snapshot",
            return_value=(100000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 1500.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["actual_notional"], 30000.0)

    def test_signal_reversal_is_reduce_only_then_deferred_until_flat(self) -> None:
        strategy = self._managed_strategy()
        bar = type("TestBar", (), {
            "bar_type": BAR_TYPE,
            "close": type("Price", (), {"as_double": lambda _self: 100.0})(),
        })()
        long_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: True,
            is_net_short=lambda _instrument: False,
        )
        flat_portfolio = SimpleNamespace(
            is_net_long=lambda _instrument: False,
            is_net_short=lambda _instrument: False,
        )
        with (
            patch("strategies.best_abcd_pattern_trailing.strategy.sizing_snapshot") as snapshot,
            patch.object(strategy, "_update_signal_state", return_value=("SHORT", False)),
            patch.object(strategy, "_has_pending_orders", return_value=False),
            patch.object(BestAbcdPatternTrailing, "portfolio", new_callable=PropertyMock, return_value=long_portfolio),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(bar)
            close.assert_called_once_with(INSTRUMENT, reduce_only=True)
            enter.assert_not_called()
            snapshot.assert_not_called()
            self.assertEqual(strategy._pending_reversal, OrderSide.SELL)

        with (
            patch.object(strategy, "_update_signal_state", return_value=(None, False)),
            patch.object(strategy, "_has_pending_orders", return_value=False),
            patch.object(BestAbcdPatternTrailing, "portfolio", new_callable=PropertyMock, return_value=flat_portfolio),
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(bar)
        enter.assert_called_once_with(OrderSide.SELL, 100.0)
        self.assertIsNone(strategy._pending_reversal)

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BestAbcdPatternTrailing(source_default_config().__class__(
                instrument_id=INSTRUMENT,
                bar_type=BAR_TYPE,
                initial_capital=100000.0,
                order_fraction=0.3,
                stop_trail_pct=-1.0,
                warmup_days=30,
            ))
        with self.assertRaises(ValueError):
            BestAbcdPatternTrailing(BestAbcdPatternTrailingConfig(
                instrument_id=INSTRUMENT,
                bar_type=BAR_TYPE,
                initial_capital=100000.0,
                order_fraction=1.1,
                warmup_days=30,
            ))


if __name__ == "__main__":
    unittest.main()
