import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_123_reversal_eli_stance import (
    Combo123ReversalEliStance,
    Combo123ReversalEliStanceConfig,
)


def _hour_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


def _day_bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Combo123ReversalEliStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Combo123ReversalEliStance(config)
        self.assertEqual(strategy.config.eli_length, 7)

    def test_advance_runs_without_exception(self) -> None:
        strategy = Combo123ReversalEliStance(
            Combo123ReversalEliStanceConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                initial_capital=100_000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                stochastic_period=5,
            )
        )
        price = 100.0
        for i in range(25):
            price += 0.2
            strategy._eli.update((price + 1.0 + price - 1.0) / 2.0)
            strategy._advance(
                _hour_bar(price - 0.1, price + 1.0, price - 1.0, price, i),
                trade=False,
            )
        for i in range(15):
            price += 0.5
            strategy._eli.update((price + 2.0 + price - 2.0) / 2.0)
            strategy._advance(_day_bar(price + 2.0, price - 2.0, price, 1000 + i), trade=False)

    def test_v3_runtime_contract_fields(self) -> None:
        """验证默认 preset 提供 V3 公共 sizing 字段。"""
        import json
        from pathlib import Path
        preset = json.loads((Path(__file__).parents[1] / "configs" / "default.json").read_text())
        for field in ("initial_capital", "leverage", "order_fraction", "max_total_exposure_fraction", "max_equivalent_leverage"):
            self.assertIn(field, preset["strategy"])

    def test_reversal_waits_for_flat_and_retries_rejected_sizing(self) -> None:
        """旧仓未平只发 reduce-only 平仓；flat 后 sizing 拒绝仍可重试。"""
        from types import SimpleNamespace

        strategy_type = Combo123ReversalEliStance
        state = {"short": True, "allow_entry": False}
        actions = []
        portfolio = SimpleNamespace(
            is_net_long=lambda _: False,
            is_net_short=lambda _: state["short"],
        )

        def enter(side, price):
            if state["allow_entry"]:
                actions.append(("entry", side))

        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=portfolio,
            close_all_positions=lambda instrument_id, *, reduce_only: actions.append(("close", reduce_only)),
            _enter=enter,
            _prev_bar=SimpleNamespace(close=SimpleNamespace(as_double=lambda: 100.0)),
        )
        strategy_type._rebalance(fake, 1, 100.0)
        self.assertEqual(actions, [("close", True)])
        state["short"] = False  # 模拟平仓成交，随后首次 sizing 拒绝。
        strategy_type._rebalance(fake, 1, 100.0)
        self.assertEqual(actions, [("close", True)])
        state["allow_entry"] = True
        strategy_type._rebalance(fake, 1, 100.0)
        self.assertEqual(actions[-1][0], "entry")



    def test_stale_open_order_cancel_waits_and_preserves_exit(self) -> None:
        """异步撤旧开仓单；目标变向/归零不撤 reduce-only 退出单。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide

        state = {"long": False, "short": False}
        orders = []
        cancelled = []
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            id="strategy",
            portfolio=SimpleNamespace(
                is_net_long=lambda _: state["long"],
                is_net_short=lambda _: state["short"],
            ),
            cache=SimpleNamespace(
                orders_open=lambda **_: orders[:],
                orders_inflight=lambda **_: orders[:],
            ),
            cancel_order=lambda order: (cancelled.append(order), setattr(order, "is_pending_cancel", True)),
        )
        old_buy = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_closed=False, is_inflight=False)
        exit_sell = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True, is_pending_cancel=False, is_closed=False, is_inflight=False)
        orders[:] = [old_buy, exit_sell]
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, -1)
        self.assertEqual(cancelled, [old_buy])
        self.assertFalse(exit_sell.is_pending_cancel)
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, -1)
        self.assertEqual(cancelled, [old_buy])  # 撤单确认前不得重复请求。
        orders.remove(old_buy)
        self.assertTrue(Combo123ReversalEliStance._has_pending(fake))  # 退出单仍需等待。
        orders.clear()
        self.assertFalse(Combo123ReversalEliStance._has_pending(fake))

        # 目标归零只撤新增开仓；同向开仓仍保留；旧仓反向时同侧挂单也须撤。
        flat_buy = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_closed=False, is_inflight=False)
        orders.append(flat_buy)
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, 1)
        self.assertEqual(cancelled, [old_buy])
        state["short"] = True
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, 1)
        self.assertEqual(cancelled, [old_buy, flat_buy])
        orders.clear()
        inflight = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_closed=False, is_inflight=True)
        orders.append(inflight)
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, 0)
        self.assertEqual(cancelled, [old_buy, flat_buy, inflight])  # 在途但未撤单的订单也可请求取消。
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, 0)
        self.assertEqual(cancelled, [old_buy, flat_buy, inflight])  # 已请求撤单后不重复取消。


    def test_real_nautilus_inflight_order_statuses(self) -> None:
        """真实 SUBMITTED/PENDING_UPDATE 可撤；PENDING_CANCEL/终态跳过。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderStatus
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        submitted = TestExecStubs.market_order()
        submitted.apply(TestEventStubs.order_submitted(submitted))
        updating = TestExecStubs.market_order()
        updating.apply(TestEventStubs.order_submitted(updating))
        updating.apply(TestEventStubs.order_accepted(updating))
        updating.apply(TestEventStubs.order_pending_update(updating))
        canceling = TestExecStubs.market_order()
        canceling.apply(TestEventStubs.order_submitted(canceling))
        canceling.apply(TestEventStubs.order_accepted(canceling))
        canceling.apply(TestEventStubs.order_pending_cancel(canceling))
        closed = TestExecStubs.market_order()
        closed.apply(TestEventStubs.order_submitted(closed))
        closed.apply(TestEventStubs.order_accepted(closed))
        closed.apply(TestEventStubs.order_canceled(closed))
        self.assertEqual((submitted.status, updating.status, canceling.status),
                         (OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE, OrderStatus.PENDING_CANCEL))
        self.assertTrue(submitted.is_inflight and updating.is_inflight and canceling.is_inflight)
        self.assertTrue(closed.is_closed)

        orders = [submitted, updating, canceling, closed]
        cancelled = []
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id=submitted.instrument_id),
            id=submitted.strategy_id,
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: orders[:], orders_inflight=lambda **_: orders[:]),
            cancel_order=cancelled.append,
        )
        Combo123ReversalEliStance._cancel_stale_open_orders(fake, -1)
        self.assertEqual(cancelled, [submitted, updating])


if __name__ == "__main__":
    unittest.main()
