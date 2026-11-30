import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.combo_123_reversal_mpvt import Combo123ReversalMpvt
from strategies.combo_123_reversal_mpvt import Combo123ReversalMpvtConfig
from strategies.combo_123_reversal_mpvt.strategy import _ComboSignalState
from strategies.combo_123_reversal_mpvt.strategy import _combine_stances
from strategies.combo_123_reversal_mpvt.strategy import _reversal_stance


class Combo123ReversalMpvtTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = Combo123ReversalMpvtConfig(
            initial_capital=100000,
            order_fraction=0.3,
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.reversal_length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.level, 50.0)
        self.assertEqual(config.pvt_level, 1.0)
        self.assertEqual(config.pvt_scale, 1.0)
        self.assertEqual(config.pvt_length, 23)
        self.assertFalse(config.trade_reverse)
        self.assertIsInstance(Combo123ReversalMpvt(config), Combo123ReversalMpvt)

    def test_reversal_stance_matches_pine_conditions(self):
        long_stance = _reversal_stance(
            close_two_bars_ago=99.0,
            previous_close=100.0,
            close=101.0,
            fast=60.0,
            slow=65.0,
            level=50.0,
            previous_stance=-1,
        )
        short_stance = _reversal_stance(
            close_two_bars_ago=101.0,
            previous_close=100.0,
            close=99.0,
            fast=40.0,
            slow=35.0,
            level=50.0,
            previous_stance=1,
        )

        self.assertEqual(long_stance, 1)
        self.assertEqual(short_stance, -1)

    def test_combination_requires_agreement_and_supports_source_reverse_flag(self):
        self.assertEqual(_combine_stances(1, 1, False), 1)
        self.assertEqual(_combine_stances(-1, -1, False), -1)
        self.assertEqual(_combine_stances(1, -1, False), 0)
        self.assertEqual(_combine_stances(1, 1, True), -1)

    def test_mpvt_requires_a_full_average_before_confirming_the_stance(self):
        state = _ComboSignalState(
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            pvt_level=1.0,
            pvt_scale=1.0,
            pvt_length=2,
            volume_scale=50000.0,
            trade_reverse=False,
        )
        state.reversal_stance = 1

        first = state.update(open_=100.0, high=100.0, low=100.0, close=100.0, volume=50000.0)
        second = state.update(open_=101.0, high=101.0, low=101.0, close=101.0, volume=50000.0)
        third = state.update(open_=102.0, high=102.0, low=102.0, close=102.0, volume=50000.0)

        self.assertEqual(first, 0)
        self.assertEqual(second, 0)
        self.assertEqual(third, 1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = Combo123ReversalMpvtConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days * 96, config.pvt_length + 1)



class V3RebalanceTests(unittest.TestCase):
    def _fake(self, state, pending, close, enter, cancel):
        from types import SimpleNamespace

        trade_id = "BTCUSDT-PERP.BINANCE"
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id=trade_id),
            id="strategy-1",
            portfolio=SimpleNamespace(
                is_net_long=lambda _: state["long"],
                is_net_short=lambda _: state["short"],
            ),
            cache=SimpleNamespace(
                orders_open=lambda **_: pending[:],
                orders_inflight=lambda **_: pending[:],
            ),
            close_all_positions=close,
            _enter=enter,
            cancel_order=cancel,
        )
        fake._pending_orders = lambda: Combo123ReversalMpvt._pending_orders(fake)
        return fake

    def test_close_then_open_and_retry_after_rejection(self) -> None:
        """反手只平一次旧仓，退出成交后可按真实空仓重新开仓。"""
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide

        state = {"long": False, "short": True}
        pending = []
        close, enter, cancel = Mock(), Mock(), Mock()
        fake = self._fake(state, pending, close, enter, cancel)
        Combo123ReversalMpvt._rebalance(fake, 1, 100.0)
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()
        exit_order = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=True, is_pending_cancel=False, is_inflight=False, is_open=True, is_active_local=False)
        pending.append(exit_order)
        Combo123ReversalMpvt._rebalance(fake, 1, 100.0)
        close.assert_called_once()
        cancel.assert_not_called()
        pending.clear()
        state["short"] = False
        matching = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_inflight=False, is_open=True, is_active_local=False)
        pending.append(matching)
        Combo123ReversalMpvt._rebalance(fake, 1, 100.0)
        enter.assert_not_called()  # 同方向开仓单仍在途，不重复提交。
        pending.clear()
        Combo123ReversalMpvt._rebalance(fake, 1, 100.0)
        Combo123ReversalMpvt._rebalance(fake, 1, 100.0)
        self.assertEqual(enter.call_count, 2)  # 首次拒单后，下一根 bar 可重试。

    def test_zero_keeps_exit_and_waits_for_stale_entry_cancel(self) -> None:
        """归零只撤增仓单；异步取消期间不重复平仓或撤保护单。"""
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        state = {"long": True, "short": False}
        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        entry = TestExecStubs.make_submitted_order(
            order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
        )
        self.assertEqual(entry.status, OrderStatus.SUBMITTED)
        self.assertTrue(entry.is_inflight)
        exit_order = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True, is_pending_cancel=False, is_inflight=False, is_open=True, is_active_local=False)
        pending = [entry, exit_order]
        close, enter, cancel = Mock(), Mock(), Mock(
            side_effect=lambda order: order.apply(TestEventStubs.order_pending_cancel(order)),
        )
        fake = self._fake(state, pending, close, enter, cancel)
        Combo123ReversalMpvt._rebalance(fake, 0, 100.0)
        cancel.assert_called_once_with(entry)
        self.assertEqual(entry.status, OrderStatus.PENDING_CANCEL)
        Combo123ReversalMpvt._rebalance(fake, 0, 100.0)
        cancel.assert_called_once()
        close.assert_not_called()
        pending.remove(entry)  # 撤单确认，原退出委托仍在途。
        Combo123ReversalMpvt._rebalance(fake, 0, 100.0)
        cancel.assert_called_once()
        close.assert_not_called()
        pending.clear()
        Combo123ReversalMpvt._rebalance(fake, 0, 100.0)
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()

    def test_direction_change_cancels_old_entry_before_reconciling_fill(self) -> None:
        """旧 BUY 在目标 SELL 下先撤；若撤单前成交，则按真实多仓先退出。"""
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        state = {"long": False, "short": False}
        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        old_buy = TestExecStubs.make_submitted_order(
            order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
        )
        self.assertEqual(old_buy.status, OrderStatus.SUBMITTED)
        self.assertTrue(old_buy.is_inflight)
        pending = [old_buy]
        close, enter, cancel = Mock(), Mock(), Mock(
            side_effect=lambda order: order.apply(TestEventStubs.order_pending_cancel(order)),
        )
        fake = self._fake(state, pending, close, enter, cancel)
        Combo123ReversalMpvt._rebalance(fake, -1, 100.0)
        cancel.assert_called_once_with(old_buy)
        self.assertEqual(old_buy.status, OrderStatus.PENDING_CANCEL)
        enter.assert_not_called()
        Combo123ReversalMpvt._rebalance(fake, -1, 100.0)
        cancel.assert_called_once()  # 等待异步结果，不重复发送取消。
        state["long"] = True  # 撤单请求与旧开仓成交竞态。
        pending.clear()
        Combo123ReversalMpvt._rebalance(fake, -1, 100.0)
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()
        state["long"] = False
        Combo123ReversalMpvt._rebalance(fake, -1, 100.0)
        enter.assert_called_once_with(OrderSide.SELL, 100.0)

    def test_real_nautilus_cancellable_states(self) -> None:
        """真实 SUBMITTED/PENDING_UPDATE 可撤；撤销中及终态不重复撤单。"""
        from types import SimpleNamespace
        from unittest.mock import Mock, call
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        def submitted_order():
            return TestExecStubs.make_submitted_order(
                order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
            )

        submitted = submitted_order()
        updating = submitted_order()
        updating.apply(TestEventStubs.order_accepted(updating))
        updating.apply(TestEventStubs.order_pending_update(updating))
        canceling = submitted_order()
        canceling.apply(TestEventStubs.order_accepted(canceling))
        canceling.apply(TestEventStubs.order_pending_cancel(canceling))
        closed = submitted_order()
        closed.apply(TestEventStubs.order_accepted(closed))
        closed.apply(TestEventStubs.order_canceled(closed))
        self.assertEqual(
            [order.status for order in (submitted, updating, canceling, closed)],
            [OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE, OrderStatus.PENDING_CANCEL, OrderStatus.CANCELED],
        )
        pending = [submitted, updating, canceling, closed]
        close, enter, cancel = Mock(), Mock(), Mock()
        fake = self._fake({"long": False, "short": False}, pending, close, enter, cancel)
        Combo123ReversalMpvt._rebalance(fake, -1, 100.0)
        cancel.assert_has_calls([call(submitted), call(updating)])
        self.assertEqual(cancel.call_count, 2)
        close.assert_not_called()
        enter.assert_not_called()

    def test_snapshot_failure_does_not_block_reduce_only_exit(self) -> None:
        """开仓快照故障时，已有仓位仍走独立的 reduce-only 退出。"""
        from unittest.mock import Mock, patch

        state = {"long": True, "short": False}
        close, enter, cancel = Mock(), Mock(), Mock()
        fake = self._fake(state, [], close, enter, cancel)
        with patch("strategies.combo_123_reversal_mpvt.strategy.sizing_snapshot", side_effect=RuntimeError("snapshot unavailable")) as snapshot:
            Combo123ReversalMpvt._rebalance(fake, 0, 100.0)
        snapshot.assert_not_called()
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()

    def test_sizing_counts_filled_and_reserved_exposure(self) -> None:
        """开仓按当前权益封顶，已有持仓和未成交开仓单分别占用额度。"""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        quantity = lambda value: SimpleNamespace(as_double=lambda: value)
        fake = SimpleNamespace(
            config=SimpleNamespace(
                instrument_id="BTCUSDT-PERP.BINANCE",
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            ),
            instrument=SimpleNamespace(
                multiplier=1.0,
                make_qty=lambda value, round_down: quantity(value),
                min_quantity=None,
                min_notional=None,
            ),
        )
        with patch("strategies.combo_123_reversal_mpvt.strategy.sizing_snapshot", return_value=(50000.0, 0.0, 0.0)) as snapshot, \
             patch("strategies.combo_123_reversal_mpvt.strategy.emit_order_sizing_approved") as approved, \
             patch("strategies.combo_123_reversal_mpvt.strategy.emit_order_sizing_rejection") as rejected:
            self.assertAlmostEqual(Combo123ReversalMpvt._quantity(fake, 100.0).as_double(), 150.0)
            approved.assert_called_once()
            self.assertEqual(approved.call_args.kwargs["context"]["target_notional"], 15000.0)
            snapshot.return_value = (50000.0, 50000.0, 0.0)
            self.assertIsNone(Combo123ReversalMpvt._quantity(fake, 100.0))
            self.assertEqual(rejected.call_args.kwargs["error"].code.canonical_code, "order_sizing_exposure_limit_exceeded")
            snapshot.return_value = (50000.0, 0.0, 50000.0)
            self.assertIsNone(Combo123ReversalMpvt._quantity(fake, 100.0))
            self.assertEqual(rejected.call_args.kwargs["error"].code.canonical_code, "order_sizing_exposure_limit_exceeded")

if __name__ == "__main__":
    unittest.main()
