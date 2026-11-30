import json
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
from types import SimpleNamespace

from algorover_backtest_core.order_sizing import OrderSizingError, OrderSizingErrorCode

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.combined_stochastic_123_reversal import (
    CombinedStochastic123Reversal,
    CombinedStochastic123ReversalConfig,
)
from strategies.combined_stochastic_123_reversal.strategy import (
    combined_signal,
    reversal123_state,
    stochastic_state,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = CombinedStochastic123ReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
            reversal_length=14,
            reversal_k_smoothing=1,
            reversal_d_length=3,
            reversal_level=50.0,
            stochastic_length=7,
            stochastic_d_length=3,
            stochastic_up_band=20.0,
            stochastic_down_band=80.0,
            trade_reverse=False,
        )
        strategy = CombinedStochastic123Reversal(config)
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertEqual(strategy.config.stochastic_length, 7)

    def test_reversal_state_preserves_source_direction_and_stickiness(self):
        self.assertEqual(
            reversal123_state((98.0, 99.0, 100.0), fast=55.0, slow=60.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((102.0, 101.0, 100.0), fast=45.0, slow=40.0, level=50.0, previous=1),
            -1,
        )
        self.assertEqual(
            reversal123_state((100.0, 101.0, 102.0), fast=45.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_stochastic_checks_are_ordered_like_pine_source(self):
        self.assertEqual(stochastic_state(50.0, up_band=20.0, down_band=80.0, previous=0), 1)
        self.assertEqual(stochastic_state(10.0, up_band=20.0, down_band=80.0, previous=1), -1)
        self.assertEqual(stochastic_state(20.0, up_band=20.0, down_band=20.0, previous=-1), -1)

    def test_combination_flattens_on_disagreement_and_can_reverse(self):
        self.assertEqual(combined_signal(1, 1, False), 1)
        self.assertEqual(combined_signal(-1, -1, True), 1)
        self.assertEqual(combined_signal(1, -1, False), 0)

    def test_rejected_entry_does_not_report_success(self):
        strategy = SimpleNamespace()
        strategy.config = SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE")
        strategy.portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        strategy._enter = lambda _side, _price: False
        self.assertFalse(CombinedStochastic123Reversal._rebalance(strategy, 1, 100.0))

    def test_latest_zero_clears_stale_reversal(self):
        rebalance = Mock(return_value=False)
        state = SimpleNamespace(
            _desired=0,
            _pending_target=None,
            _sizing_rejected_target=None, _sizing_rejected_code=None,
            _cancel_conflicting_orders=Mock(return_value=True),
            _rebalance=rebalance,
        )
        CombinedStochastic123Reversal._apply_target(state, 1, 100.0, True)
        self.assertEqual(state._pending_target, 1)
        rebalance.assert_not_called()

        state._cancel_conflicting_orders.return_value = False
        rebalance.return_value = True
        CombinedStochastic123Reversal._apply_target(state, 0, 101.0, True)
        rebalance.assert_called_once_with(0, 101.0)
        self.assertIsNone(state._pending_target)
        self.assertEqual(state._desired, 0)

    def test_conflicting_open_order_waits_for_cancel_confirmation(self):
        entry = SimpleNamespace(
            is_reduce_only=False, side=OrderSide.BUY,
            is_pending_cancel=False, is_inflight=False, is_closed=False,
        )
        exit_order = SimpleNamespace(is_reduce_only=True)
        orders = [entry, exit_order]
        cancel = Mock()
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="market"), id="strategy",
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: orders, orders_inflight=lambda **_: [entry]),
            cancel_order=cancel,
        )
        self.assertTrue(CombinedStochastic123Reversal._cancel_conflicting_orders(state, 0))
        cancel.assert_called_once_with(entry)
        entry.is_pending_cancel = True
        orders.clear()
        self.assertTrue(CombinedStochastic123Reversal._cancel_conflicting_orders(state, 0))
        cancel.assert_called_once_with(entry)
        # SUBMITTED/PENDING_UPDATE 可在 is_inflight 为真时发起撤单。
        entry.is_pending_cancel = False
        entry.is_inflight = True
        state.cache.orders_inflight = lambda **_: [entry]
        cancel.reset_mock()
        self.assertTrue(CombinedStochastic123Reversal._cancel_conflicting_orders(state, 0))
        cancel.assert_called_once_with(entry)
        entry.is_closed = True
        cancel.reset_mock()
        self.assertTrue(CombinedStochastic123Reversal._cancel_conflicting_orders(state, 0))
        cancel.assert_not_called()
        state.cache.orders_inflight = lambda **_: []
        self.assertFalse(CombinedStochastic123Reversal._cancel_conflicting_orders(state, 0))

    def test_opposite_position_only_submits_reduce_only_close(self):
        close = Mock()
        enter = Mock(return_value=True)
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: True),
            close_all_positions=close,
            _enter=enter,
        )
        self.assertFalse(CombinedStochastic123Reversal._rebalance(state, 1, 100.0))
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()
        state.portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        self.assertTrue(CombinedStochastic123Reversal._rebalance(state, 1, 101.0))
        self.assertEqual(enter.call_count, 1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = CombinedStochastic123ReversalConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        CombinedStochastic123Reversal(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))



class DeterministicSizingRejectionTests(unittest.TestCase):
    def test_typed_rejection_keeps_canonical_code(self):
        error = OrderSizingError(OrderSizingErrorCode.INVALID_QUANTITY, "invalid rules")
        state = SimpleNamespace(
            instrument=object(), config=SimpleNamespace(instrument_id="market"),
            _pending_target=1, _sizing_rejected_target=None, _sizing_rejected_code=None,
        )
        with patch("strategies.combined_stochastic_123_reversal.strategy.sizing_snapshot", side_effect=error), \
             patch("strategies.combined_stochastic_123_reversal.strategy.emit_order_sizing_rejection") as emit:
            self.assertIsNone(CombinedStochastic123Reversal._qty(state, 100.0))
        self.assertEqual(state._sizing_rejected_target, 1)
        self.assertEqual(state._sizing_rejected_code, OrderSizingErrorCode.INVALID_QUANTITY)
        self.assertIs(emit.call_args.kwargs["error"], error)

    def test_same_signal_waits_for_reset_before_new_sizing(self):
        calls = []
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="market"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _desired=0, _pending_target=None,
            _sizing_rejected_target=None, _sizing_rejected_code=None,
            _cancel_conflicting_orders=Mock(return_value=False),
        )
        def rebalance(signal, _price):
            calls.append(signal)
            if signal != 0:
                state._sizing_rejected_target = signal
                state._sizing_rejected_code = "order_size_below_minimum"
                return False
            return True
        state._rebalance = rebalance
        CombinedStochastic123Reversal._apply_target(state, 1, 100.0, True)
        CombinedStochastic123Reversal._apply_target(state, 1, 101.0, True)
        self.assertEqual(calls, [1])
        self.assertEqual(state._sizing_rejected_code, "order_size_below_minimum")
        CombinedStochastic123Reversal._apply_target(state, 0, 102.0, True)
        CombinedStochastic123Reversal._apply_target(state, 1, 103.0, True)
        self.assertEqual(calls, [1, 0, 1])

    def test_rejection_does_not_block_old_position_exit(self):
        close = Mock()
        enter = Mock()
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="market"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: True),
            _desired=0, _pending_target=1,
            _sizing_rejected_target=1, _sizing_rejected_code="order_quantity_invalid",
            _cancel_conflicting_orders=Mock(return_value=False),
            close_all_positions=close, _enter=enter,
        )
        state._rebalance = lambda signal, price: CombinedStochastic123Reversal._rebalance(state, signal, price)
        CombinedStochastic123Reversal._apply_target(state, 1, 100.0, True)
        close.assert_called_once_with("market", reduce_only=True)
        enter.assert_not_called()

if __name__ == "__main__":
    unittest.main()
