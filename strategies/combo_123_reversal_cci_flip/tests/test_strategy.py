import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from algorover_backtest_core.order_sizing import OrderSizingError, OrderSizingErrorCode

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_123_reversal_cci_flip import Combo123ReversalCciFlip, Combo123ReversalCciFlipConfig


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = Combo123ReversalCciFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000,
            order_fraction=0.3,
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            cci_fast_ma=10,
            cci_slow_ma=20,
        )
        self.strategy = Combo123ReversalCciFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.cci_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 40000.0
        for index in range(80):
            close += 80.0 if index % 2 == 0 else -40.0
            bar = _bar(self.bar_type, close + 50.0, close - 50.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 70:
                self.assertIsNotNone(result)

    def test_rejected_entry_does_not_report_success(self):
        strategy = SimpleNamespace()
        strategy.config = SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE")
        strategy.portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        strategy._enter = lambda _side, _price: False
        self.assertFalse(Combo123ReversalCciFlip._rebalance(strategy, 1, 100.0))

    def test_latest_zero_clears_stale_reversal(self):
        rebalance = Mock(return_value=False)
        state = SimpleNamespace(
            _desired=0,
            _pending_target=None,
            _sizing_rejected_target=None, _sizing_rejected_code=None,
            _cancel_conflicting_orders=Mock(return_value=True),
            _rebalance=rebalance,
        )
        Combo123ReversalCciFlip._apply_target(state, 1, 100.0, True)
        self.assertEqual(state._pending_target, 1)
        rebalance.assert_not_called()

        state._cancel_conflicting_orders.return_value = False
        rebalance.return_value = True
        Combo123ReversalCciFlip._apply_target(state, 0, 101.0, True)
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
        self.assertTrue(Combo123ReversalCciFlip._cancel_conflicting_orders(state, 0))
        cancel.assert_called_once_with(entry)
        entry.is_pending_cancel = True
        orders.clear()
        self.assertTrue(Combo123ReversalCciFlip._cancel_conflicting_orders(state, 0))
        cancel.assert_called_once_with(entry)
        # SUBMITTED/PENDING_UPDATE 可在 is_inflight 为真时发起撤单。
        entry.is_pending_cancel = False
        entry.is_inflight = True
        state.cache.orders_inflight = lambda **_: [entry]
        cancel.reset_mock()
        self.assertTrue(Combo123ReversalCciFlip._cancel_conflicting_orders(state, 0))
        cancel.assert_called_once_with(entry)
        entry.is_closed = True
        cancel.reset_mock()
        self.assertTrue(Combo123ReversalCciFlip._cancel_conflicting_orders(state, 0))
        cancel.assert_not_called()
        state.cache.orders_inflight = lambda **_: []
        self.assertFalse(Combo123ReversalCciFlip._cancel_conflicting_orders(state, 0))

    def test_opposite_position_only_submits_reduce_only_close(self):
        close = Mock()
        enter = Mock(return_value=True)
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: True),
            close_all_positions=close,
            _enter=enter,
        )
        self.assertFalse(Combo123ReversalCciFlip._rebalance(state, 1, 100.0))
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()
        state.portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        self.assertTrue(Combo123ReversalCciFlip._rebalance(state, 1, 101.0))
        self.assertEqual(enter.call_count, 1)



class DeterministicSizingRejectionTests(unittest.TestCase):
    def test_typed_rejection_keeps_canonical_code(self):
        error = OrderSizingError(OrderSizingErrorCode.INVALID_QUANTITY, "invalid rules")
        state = SimpleNamespace(
            instrument=object(), config=SimpleNamespace(instrument_id="market"),
            _pending_target=1, _sizing_rejected_target=None, _sizing_rejected_code=None,
        )
        with patch("strategies.combo_123_reversal_cci_flip.strategy.sizing_snapshot", side_effect=error), \
             patch("strategies.combo_123_reversal_cci_flip.strategy.emit_order_sizing_rejection") as emit:
            self.assertIsNone(Combo123ReversalCciFlip._qty(state, 100.0))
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
        Combo123ReversalCciFlip._apply_target(state, 1, 100.0, True)
        Combo123ReversalCciFlip._apply_target(state, 1, 101.0, True)
        self.assertEqual(calls, [1])
        self.assertEqual(state._sizing_rejected_code, "order_size_below_minimum")
        Combo123ReversalCciFlip._apply_target(state, 0, 102.0, True)
        Combo123ReversalCciFlip._apply_target(state, 1, 103.0, True)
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
        state._rebalance = lambda signal, price: Combo123ReversalCciFlip._rebalance(state, signal, price)
        Combo123ReversalCciFlip._apply_target(state, 1, 100.0, True)
        close.assert_called_once_with("market", reduce_only=True)
        enter.assert_not_called()

if __name__ == "__main__":
    unittest.main()
