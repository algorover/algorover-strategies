import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_123_reversal_cmo_disparity_flip import (
    Combo123ReversalCmoDisparityFlip,
    Combo123ReversalCmoDisparityFlipConfig,
)
from strategies.combo_123_reversal_cmo_disparity_flip.strategy import cmod_disparity_state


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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        self.config = Combo123ReversalCmoDisparityFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            ema_first_length=10,
            ema_second_length=8,
            ema_third_length=5,
        )
        self.strategy = Combo123ReversalCmoDisparityFlip(self.config)

    def test_cmod_disparity_state(self) -> None:
        self.assertEqual(
            cmod_disparity_state(
                close=100.0,
                ema_first=95.0,
                ema_second=98.0,
                ema_third=99.5,
                previous=0,
            ),
            1,
        )

    def test_advance_numeric_path(self) -> None:
        close = 38000.0
        for index in range(40):
            close += 70.0 if index % 2 == 0 else -35.0
            bar = _bar(self.bar_type, close + 60.0, close - 60.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 30:
                self.assertIsNotNone(result)


    def test_v3_sizing_contract(self):
        """V3 开仓必须显式传入当前持仓与挂单敞口。"""
        import inspect
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip
        source = inspect.getsource(Combo123ReversalCmoDisparityFlip._qty)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)

    def test_v3_advance_checks_pending_before_commit(self):
        import inspect
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip
        source = inspect.getsource(Combo123ReversalCmoDisparityFlip._apply_target)
        self.assertLess(source.index("_has_pending"), source.rindex("self._desired ="))


    def _target_state(self, *, short=False, pending=False, allow_entry=True):
        """用真实持仓和委托状态模拟 bar 间异步成交结果。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        state = {"short": short, "long": False, "pending": pending, "allow_entry": allow_entry, "orders": []}
        actions = []

        def enter(side, price):
            actions.append(("entry", side, state["short"]))
            if not state["allow_entry"]:
                fake._sizing_rejected_target = 1 if side == OrderSide.BUY else -1
                return False
            return True

        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(
                is_net_long=lambda _: state["long"],
                is_net_short=lambda _: state["short"],
            ),
            _desired=0,
            _pending_target=None,
            _sizing_rejected_target=None,
            _has_pending=lambda: state["pending"] or bool(state["orders"]),
            cache=SimpleNamespace(
                orders_open=lambda **kwargs: state["orders"],
                orders_inflight=lambda **kwargs: [],
            ),
            id="strategy",
            cancel_order=lambda order: (actions.append(("cancel", order)), setattr(order, "is_pending_cancel", True)),
            close_all_positions=lambda instrument_id, *, reduce_only: actions.append(("close", reduce_only)),
            _enter=enter,
        )
        fake._rebalance = lambda target, price: Combo123ReversalCmoDisparityFlip._rebalance(fake, target, price)
        fake._cancel_stale_entries = lambda target: Combo123ReversalCmoDisparityFlip._cancel_stale_entries(fake, target)
        return fake, state, actions

    def test_reversal_waits_for_flat_and_blocks_sizing_retry(self):
        """旧仓先 reduce-only，sizing 拒绝后同向信号不自动重试。"""
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        fake, state, actions = self._target_state(short=True, pending=True, allow_entry=False)
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 100.0)
        self.assertEqual(actions, [])
        self.assertEqual(fake._pending_target, 1)
        state["pending"] = False
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 101.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = True
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 102.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = False
        state["short"] = False
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 103.0)
        self.assertEqual(actions[-1], ("entry", OrderSide.BUY, False))
        self.assertIsNone(fake._pending_target)
        self.assertEqual(fake._sizing_rejected_target, 1)
        state["allow_entry"] = True
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 104.0)
        self.assertEqual(len([action for action in actions if action[0] == "entry"]), 1)
        self.assertEqual(fake._desired, 0)
        self.assertIsNone(fake._pending_target)
        # 明确归零后再次转多，才重新评估已修正的 sizing 输入。
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 105.0)
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 106.0)
        self.assertEqual(len([action for action in actions if action[0] == "entry"]), 2)
        self.assertEqual(fake._desired, 1)
        self.assertIsNone(fake._sizing_rejected_target)

    def test_sizing_rejection_records_direction_without_submitting(self):
        """开仓数量被拒绝时仅锁定该方向，委托尚未提交。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        submitted = []
        fake = SimpleNamespace(_qty=lambda price: None,
                               _sizing_rejected_target=None,
                               submit_order=lambda order: submitted.append(order))
        self.assertFalse(Combo123ReversalCmoDisparityFlip._enter(fake, OrderSide.BUY, 100.0))
        self.assertEqual(fake._sizing_rejected_target, 1)
        self.assertEqual(submitted, [])

    def test_sizing_rejection_does_not_block_reduce_only_exit(self):
        """确定性拒绝后目标归零，已有真实仓位仍须安全退出。"""
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        fake, state, actions = self._target_state()
        fake._sizing_rejected_target = 1
        state["long"] = True
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 100.0)
        self.assertEqual(actions, [("close", True)])
        self.assertEqual(fake._sizing_rejected_target, None)
        state["long"] = False
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 101.0)
        self.assertEqual(fake._desired, 0)

    def test_explicit_flat_clears_stale_reversal(self):
        """反手排队期间最新 0 信号覆盖旧 BUY 目标，平旧空仓后不再开仓。"""
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        fake, state, actions = self._target_state(short=True, pending=True)
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 100.0)
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 101.0)
        self.assertEqual(fake._pending_target, 0)
        self.assertEqual(actions, [])
        state["pending"] = False
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 102.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = True
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 103.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = False
        state["short"] = False
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 104.0)
        self.assertEqual(actions, [("close", True)])
        self.assertEqual(fake._desired, 0)
        self.assertIsNone(fake._pending_target)

    def test_rejected_or_canceled_entry_retries_same_signal(self):
        """提交后异步拒绝或取消使真实仓位仍 flat，同向信号必须重试。"""
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        for terminal_state in ("rejected", "canceled"):
            with self.subTest(terminal_state=terminal_state):
                fake, state, actions = self._target_state()
                Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 100.0)
                self.assertEqual(fake._desired, 1)
                self.assertEqual(actions, [("entry", OrderSide.BUY, False)])
                state["pending"] = True
                Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 101.0)
                self.assertEqual(len(actions), 1)
                state["pending"] = False
                Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 102.0)
                self.assertEqual(actions, [("entry", OrderSide.BUY, False)] * 2)
                state["long"] = True
                Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 103.0)
                self.assertEqual(len(actions), 2)

    def test_stale_opening_orders_cancel_before_position_reconciliation(self):
        """归零、反向和同向已有仓位均撤旧增仓；等待确认后按真实仓位处理。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        fake, state, actions = self._target_state()
        opening = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_pending_cancel=False, is_closed=False, is_inflight=False)
        exit_order = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True,
                                     is_pending_cancel=False, is_closed=False, is_inflight=False)
        state["orders"][:] = [opening, exit_order]
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 100.0)
        self.assertEqual(actions, [("cancel", opening)])
        self.assertEqual(fake._pending_target, 0)
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 101.0)
        self.assertEqual(actions, [("cancel", opening)])
        state["orders"][:] = [exit_order]  # 开仓撤销已确认，退出委托仍在途。
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 102.0)
        self.assertEqual(actions, [("cancel", opening)])
        state["orders"].clear()
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 0, 103.0)
        self.assertEqual(fake._desired, 0)
        self.assertEqual(actions, [("cancel", opening)])

        old_buy = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_pending_cancel=False, is_closed=False, is_inflight=True)
        state["orders"].append(old_buy)
        Combo123ReversalCmoDisparityFlip._apply_target(fake, -1, 104.0)
        self.assertEqual(actions[-1], ("cancel", old_buy))  # SUBMITTED 仍可撤。
        Combo123ReversalCmoDisparityFlip._apply_target(fake, -1, 105.0)
        self.assertEqual(actions.count(("cancel", old_buy)), 1)
        state["orders"].clear()
        state["long"] = True  # 撤单与成交竞态，以真实持仓为准先平仓。
        Combo123ReversalCmoDisparityFlip._apply_target(fake, -1, 106.0)
        self.assertEqual(actions[-1], ("close", True))
        state["long"] = False
        Combo123ReversalCmoDisparityFlip._apply_target(fake, -1, 107.0)
        self.assertEqual(actions[-1][0], "entry")
        self.assertEqual(actions[-1][1], OrderSide.SELL)

        state["long"] = True
        state["orders"].append(SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                                is_pending_cancel=False, is_closed=False, is_inflight=False))
        Combo123ReversalCmoDisparityFlip._apply_target(fake, 1, 108.0)
        self.assertEqual(actions[-1][0], "cancel")


    def test_real_nautilus_inflight_states_are_cancelable(self):
        """真实 Order 的 SUBMITTED/PENDING_UPDATE 可撤，PENDING_CANCEL 不重复撤。"""
        from nautilus_trader.common.component import TestClock
        from nautilus_trader.common.factories import OrderFactory
        from nautilus_trader.core.uuid import UUID4
        from nautilus_trader.model.enums import OrderSide
        from nautilus_trader.model.events import OrderDenied, OrderPendingCancel, OrderPendingUpdate, OrderSubmitted
        from nautilus_trader.model.identifiers import AccountId, InstrumentId, StrategyId, TraderId
        from nautilus_trader.model.objects import Quantity
        from strategies.combo_123_reversal_cmo_disparity_flip.strategy import Combo123ReversalCmoDisparityFlip

        factory = OrderFactory(TraderId("TRADER-001"), StrategyId("S-001"), TestClock())
        instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")

        def order_in_state(event_class):
            order = factory.market(instrument_id, OrderSide.BUY, Quantity.from_int(1))
            fields = dict(trader_id=order.trader_id, strategy_id=order.strategy_id,
                          instrument_id=order.instrument_id, client_order_id=order.client_order_id,
                          account_id=AccountId("SIM-000"), event_id=UUID4(), ts_event=0, ts_init=0)
            order.apply(OrderSubmitted(**fields))
            if event_class is not OrderSubmitted:
                order.apply(event_class(**fields, venue_order_id=None))
            return order

        submitted = order_in_state(OrderSubmitted)
        updating = order_in_state(OrderPendingUpdate)
        canceling = order_in_state(OrderPendingCancel)
        denied = factory.market(instrument_id, OrderSide.BUY, Quantity.from_int(1))
        denied.apply(OrderDenied(trader_id=denied.trader_id, strategy_id=denied.strategy_id,
                                 instrument_id=denied.instrument_id, client_order_id=denied.client_order_id,
                                 reason="test", event_id=UUID4(), ts_init=0))
        self.assertTrue(denied.is_closed)
        self.assertTrue(all(order.is_inflight for order in (submitted, updating, canceling)))
        self.assertFalse(submitted.is_pending_cancel)
        self.assertFalse(updating.is_pending_cancel)
        self.assertTrue(canceling.is_pending_cancel)

        fake, state, actions = self._target_state()
        fake.cancel_order = lambda order: actions.append(("cancel", order))
        state["orders"][:] = [submitted, updating, canceling, denied]
        self.assertTrue(Combo123ReversalCmoDisparityFlip._cancel_stale_entries(fake, 0))
        self.assertEqual(actions, [("cancel", submitted), ("cancel", updating)])



if __name__ == "__main__":
    unittest.main()
