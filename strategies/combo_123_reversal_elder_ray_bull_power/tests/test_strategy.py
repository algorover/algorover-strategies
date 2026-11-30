import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.combo_123_reversal_elder_ray_bull_power import (
    Combo123ReversalElderRayBullPower,
    Combo123ReversalElderRayBullPowerConfig,
)
from strategies.combo_123_reversal_elder_ray_bull_power.strategy import (
    bull_power_state,
    combined_signal,
    reversal123_state,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, hour: int) -> Bar:
    timestamp = hour * 3_600_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = Combo123ReversalElderRayBullPowerConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )

    def test_fmz_defaults_construct_explicitly(self) -> None:
        self.assertEqual(self.config.stochastic_period, 14)
        self.assertEqual(self.config.stochastic_k_smoothing, 1)
        self.assertEqual(self.config.stochastic_d_period, 3)
        self.assertEqual(self.config.stochastic_level, 50.0)
        self.assertEqual(self.config.bull_power_ema_length, 13)
        self.assertEqual(self.config.bull_power_trigger, 0.0)
        self.assertFalse(self.config.trade_reverse)

    def test_sticky_components_and_combination(self) -> None:
        self.assertEqual(
            reversal123_state((90.0, 100.0, 105.0), fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(bull_power_state(day_high=105.0, ema=100.0, trigger=0.0, previous=0), 1)
        self.assertEqual(bull_power_state(day_high=100.0, ema=100.0, trigger=0.0, previous=1), 1)
        self.assertEqual(combined_signal(1, 1, trade_reverse=False), 1)
        self.assertEqual(combined_signal(1, -1, trade_reverse=False), 0)
        self.assertEqual(combined_signal(1, 1, trade_reverse=True), -1)

    def test_numeric_bar_path_and_daily_high_reset(self) -> None:
        strategy = Combo123ReversalElderRayBullPower(self.config)
        result = None
        for hour in range(40):
            close = 100.0 + hour + (2.0 if hour % 3 == 0 else 0.0)
            result = strategy._advance(
                _bar(self.bar_type, close + 3.0, close - 3.0, close, hour),
                trade=False,
            )
        self.assertIsNotNone(result)
        self.assertEqual(strategy._day_key, (1970, 2))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = Combo123ReversalElderRayBullPowerConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy("combo_123_reversal_elder_ray_bull_power", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, Combo123ReversalElderRayBullPower)
        self.assertIs(resolved.config_cls, Combo123ReversalElderRayBullPowerConfig)


    def test_v3_sizing_contract(self):
        """V3 开仓必须显式传入当前持仓与挂单敞口。"""
        import inspect
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower
        source = inspect.getsource(Combo123ReversalElderRayBullPower._qty)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)

    def test_v3_advance_checks_pending_before_commit(self):
        import inspect
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower
        source = inspect.getsource(Combo123ReversalElderRayBullPower._apply_target)
        self.assertLess(source.index("_has_pending"), source.rindex("self._desired ="))


    def _target_state(self, *, short=False, pending=False, allow_entry=True):
        """用真实持仓和委托状态模拟 bar 间异步成交结果。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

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
        fake._rebalance = lambda target, price: Combo123ReversalElderRayBullPower._rebalance(fake, target, price)
        fake._cancel_stale_entries = lambda target: Combo123ReversalElderRayBullPower._cancel_stale_entries(fake, target)
        return fake, state, actions

    def test_reversal_waits_for_flat_and_blocks_sizing_retry(self):
        """旧仓先 reduce-only，sizing 拒绝后同向信号不自动重试。"""
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

        fake, state, actions = self._target_state(short=True, pending=True, allow_entry=False)
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 100.0)
        self.assertEqual(actions, [])
        self.assertEqual(fake._pending_target, 1)
        state["pending"] = False
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 101.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = True
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 102.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = False
        state["short"] = False
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 103.0)
        self.assertEqual(actions[-1], ("entry", OrderSide.BUY, False))
        self.assertIsNone(fake._pending_target)
        self.assertEqual(fake._sizing_rejected_target, 1)
        state["allow_entry"] = True
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 104.0)
        self.assertEqual(len([action for action in actions if action[0] == "entry"]), 1)
        self.assertEqual(fake._desired, 0)
        self.assertIsNone(fake._pending_target)
        # 明确归零后再次转多，才重新评估已修正的 sizing 输入。
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 105.0)
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 106.0)
        self.assertEqual(len([action for action in actions if action[0] == "entry"]), 2)
        self.assertEqual(fake._desired, 1)
        self.assertIsNone(fake._sizing_rejected_target)

    def test_sizing_rejection_records_direction_without_submitting(self):
        """开仓数量被拒绝时仅锁定该方向，委托尚未提交。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

        submitted = []
        fake = SimpleNamespace(_qty=lambda price: None,
                               _sizing_rejected_target=None,
                               submit_order=lambda order: submitted.append(order))
        self.assertFalse(Combo123ReversalElderRayBullPower._enter(fake, OrderSide.BUY, 100.0))
        self.assertEqual(fake._sizing_rejected_target, 1)
        self.assertEqual(submitted, [])

    def test_sizing_rejection_does_not_block_reduce_only_exit(self):
        """确定性拒绝后目标归零，已有真实仓位仍须安全退出。"""
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

        fake, state, actions = self._target_state()
        fake._sizing_rejected_target = 1
        state["long"] = True
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 100.0)
        self.assertEqual(actions, [("close", True)])
        self.assertEqual(fake._sizing_rejected_target, None)
        state["long"] = False
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 101.0)
        self.assertEqual(fake._desired, 0)

    def test_explicit_flat_clears_stale_reversal(self):
        """反手排队期间最新 0 信号覆盖旧 BUY 目标，平旧空仓后不再开仓。"""
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

        fake, state, actions = self._target_state(short=True, pending=True)
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 100.0)
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 101.0)
        self.assertEqual(fake._pending_target, 0)
        self.assertEqual(actions, [])
        state["pending"] = False
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 102.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = True
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 103.0)
        self.assertEqual(actions, [("close", True)])
        state["pending"] = False
        state["short"] = False
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 104.0)
        self.assertEqual(actions, [("close", True)])
        self.assertEqual(fake._desired, 0)
        self.assertIsNone(fake._pending_target)

    def test_rejected_or_canceled_entry_retries_same_signal(self):
        """提交后异步拒绝或取消使真实仓位仍 flat，同向信号必须重试。"""
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

        for terminal_state in ("rejected", "canceled"):
            with self.subTest(terminal_state=terminal_state):
                fake, state, actions = self._target_state()
                Combo123ReversalElderRayBullPower._apply_target(fake, 1, 100.0)
                self.assertEqual(fake._desired, 1)
                self.assertEqual(actions, [("entry", OrderSide.BUY, False)])
                state["pending"] = True
                Combo123ReversalElderRayBullPower._apply_target(fake, 1, 101.0)
                self.assertEqual(len(actions), 1)
                state["pending"] = False
                Combo123ReversalElderRayBullPower._apply_target(fake, 1, 102.0)
                self.assertEqual(actions, [("entry", OrderSide.BUY, False)] * 2)
                state["long"] = True
                Combo123ReversalElderRayBullPower._apply_target(fake, 1, 103.0)
                self.assertEqual(len(actions), 2)

    def test_stale_opening_orders_cancel_before_position_reconciliation(self):
        """归零、反向和同向已有仓位均撤旧增仓；等待确认后按真实仓位处理。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

        fake, state, actions = self._target_state()
        opening = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_pending_cancel=False, is_closed=False, is_inflight=False)
        exit_order = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True,
                                     is_pending_cancel=False, is_closed=False, is_inflight=False)
        state["orders"][:] = [opening, exit_order]
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 100.0)
        self.assertEqual(actions, [("cancel", opening)])
        self.assertEqual(fake._pending_target, 0)
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 101.0)
        self.assertEqual(actions, [("cancel", opening)])
        state["orders"][:] = [exit_order]  # 开仓撤销已确认，退出委托仍在途。
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 102.0)
        self.assertEqual(actions, [("cancel", opening)])
        state["orders"].clear()
        Combo123ReversalElderRayBullPower._apply_target(fake, 0, 103.0)
        self.assertEqual(fake._desired, 0)
        self.assertEqual(actions, [("cancel", opening)])

        old_buy = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_pending_cancel=False, is_closed=False, is_inflight=True)
        state["orders"].append(old_buy)
        Combo123ReversalElderRayBullPower._apply_target(fake, -1, 104.0)
        self.assertEqual(actions[-1], ("cancel", old_buy))  # SUBMITTED 仍可撤。
        Combo123ReversalElderRayBullPower._apply_target(fake, -1, 105.0)
        self.assertEqual(actions.count(("cancel", old_buy)), 1)
        state["orders"].clear()
        state["long"] = True  # 撤单与成交竞态，以真实持仓为准先平仓。
        Combo123ReversalElderRayBullPower._apply_target(fake, -1, 106.0)
        self.assertEqual(actions[-1], ("close", True))
        state["long"] = False
        Combo123ReversalElderRayBullPower._apply_target(fake, -1, 107.0)
        self.assertEqual(actions[-1][0], "entry")
        self.assertEqual(actions[-1][1], OrderSide.SELL)

        state["long"] = True
        state["orders"].append(SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                                is_pending_cancel=False, is_closed=False, is_inflight=False))
        Combo123ReversalElderRayBullPower._apply_target(fake, 1, 108.0)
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
        from strategies.combo_123_reversal_elder_ray_bull_power.strategy import Combo123ReversalElderRayBullPower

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
        self.assertTrue(Combo123ReversalElderRayBullPower._cancel_stale_entries(fake, 0))
        self.assertEqual(actions, [("cancel", submitted), ("cancel", updating)])



if __name__ == "__main__":
    unittest.main()
