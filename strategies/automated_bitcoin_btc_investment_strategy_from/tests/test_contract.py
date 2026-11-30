from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from algorover_backtest_core.order_sizing import ExposureSnapshot
from nautilus_trader.model.enums import OrderSide, PositionSide

PACKAGE = Path(__file__).resolve().parents[1]
DESCRIPTOR = resolve_strategy(PACKAGE.name, strategies_root=PACKAGE.parent)
Strategy = DESCRIPTOR.strategy_cls
MOD = __import__(Strategy.__module__, fromlist=["Strategy"])


def config(**overrides):
    preset = json.loads((PACKAGE / "configs/default.json").read_text())
    return instantiate_config_class(DESCRIPTOR.config_cls, preset["strategy"] | overrides)


def harness(settings):
    """交易所桩只负责记录指令。测试显式推进成交、终结和实际仓位。"""
    submitted = []
    positions = []
    working = []
    inflight = []
    strategy = SimpleNamespace(
        config=settings,
        id="strategy-unit-test",
        instrument=SimpleNamespace(
            multiplier=1.0, min_quantity=0.01, min_notional=5.0,
            price_increment=0.01, make_price=lambda price: round(price, 2),
            make_qty=lambda raw, *, round_down: int(float(raw) * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            order=lambda _id: SimpleNamespace(is_reduce_only=True, tags=["source-exit"]),
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            limit=lambda **kwargs: ("LIMIT", kwargs["order_side"], kwargs["quantity"], kwargs["price"], kwargs.get("reduce_only", False)),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=lambda order, **_: submitted.append(order),
        modify_order=lambda order, *, quantity, price: submitted.append(
            ("MODIFY", order.client_order_id, quantity, price)
        ),
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    strategy._is_target = Strategy._is_target
    for name in (
        "on_reset", "on_bar", "_process_bar", "_submit_entry", "_state", "_reconcile_exit",
        "on_order_accepted", "on_order_canceled", "on_order_cancel_rejected", "on_order_rejected", "on_position_changed",
        "on_position_closed", "_reconcile_targets",
    ):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 14400000000000,
        open=opening, high=high, low=low, close=close, volume=volume,
    )


class V3ExposureTest(unittest.TestCase):
    """已有持仓或预留挂单占满当前权益上限时，实际开仓路径必须拒绝。"""

    @patch.object(MOD, "account_exposure_snapshot")
    def test_current_equity_cap_rejects_filled_and_reserved_openings(self, snapshot):
        settings = config()
        strategy, submitted, *_ = harness(settings)
        # 将当前权益降到初始资金的一半，避免错误使用初始资金仍能通过测试。
        equity = float(settings.initial_capital) / 2
        maximum = min(
            equity * float(settings.max_equivalent_leverage),
            equity * float(settings.leverage) * float(settings.max_total_exposure_fraction),
        )
        for gross, reserved in ((maximum, 0.0), (0.0, maximum)):
            with self.subTest(gross=gross, reserved=reserved):
                snapshot.return_value = ExposureSnapshot(equity, gross, reserved)
                output = StringIO()
                with redirect_stdout(output):
                    strategy._submit_entry(100.0)
                event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
                self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
                self.assertEqual(event["error"]["effect"], "known_no_effect")
                self.assertFalse(event["error"]["retry_safe"])
                self.assertEqual(event["error"]["recovery"], "correct_input")
                self.assertFalse(submitted)


class ContractTest(unittest.TestCase):
    def test_discovery(self):
        settings = config()
        instance = Strategy(settings)
        self.assertEqual(instance.config.lead_type, "tema")
        self.assertEqual(instance.config.follow_type, "lsma")
        self.assertEqual(instance.config.initial_capital, 5000)
        with self.assertRaises(ValueError):
            Strategy(config(first_slice_pct=90.0))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(5000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_default_indicators_and_opening(self, approved, snapshot):
        from math import sin

        settings = config()
        strategy, submitted, _, _, _ = harness(settings)
        oscillator = MOD.TrendAndTrail(settings)
        for i in range(220):
            price = 100 + i * 0.2 + 4 * sin(i / 5) + 2 * sin(i / 13)
            entry, _ = oscillator.update(price + 1, price - 1, price)
            self.assertEqual(entry, i in (132, 160, 187), i)
            if i <= 132:
                strategy.on_bar(bar(settings, i, (price, price + 1, price - 1, price, 1)))
            if i < 132:
                self.assertFalse(submitted)
        self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 38.4, False)])
        self.assertEqual(snapshot.call_count, 1)

    def test_independent_limits_keep_initial_reservation_and_do_not_rearm(self):
        settings = config()
        strategy, submitted, positions, working, _ = harness(settings)
        history = []
        opening = SimpleNamespace(filled_qty=10, tags=None, is_reduce_only=False, client_order_id="E1")
        orders = {"E1": opening}
        strategy.cache.order = orders.get
        strategy.cache.orders_for_position = lambda _id: history
        strategy._signal = SimpleNamespace(update=lambda *_: (False, False))
        position = SimpleNamespace(id="P1", opening_order_id="E1", side=PositionSide.LONG, quantity=10, avg_px_open=100)
        positions.append(position)
        # 成交时只记录实仓，收盘第一次看见仓位后才发布两个限价。
        self.assertFalse(submitted)
        strategy.on_bar(bar(settings, 0, (100, 101, 99, 100, 1)))
        self.assertEqual(submitted, [("LIMIT", OrderSide.SELL, 2, 115, True),
                                     ("LIMIT", OrderSide.SELL, 2, 130, True)])
        t1 = SimpleNamespace(client_order_id="T1", tags=["source-tp:1:E1"], price=115, leaves_qty=2,
                             filled_qty=0, is_reduce_only=True)
        t2 = SimpleNamespace(client_order_id="T2", tags=["source-tp:2:E1"], price=130, leaves_qty=2,
                             filled_qty=0, is_reduce_only=True)
        working.extend((t1, t2))
        history.extend((t1, t2))
        orders.update(T1=t1, T2=t2)
        position.quantity = 9.5
        t1.leaves_qty, t1.filled_qty = 1.5, 0.5
        strategy.on_bar(bar(settings, 1, (100, 101, 99, 100, 1)))
        self.assertEqual(len(submitted), 2)
        # 入场余单迟成交，调整止盈总量必须把同腿先前成交算回。
        opening.filled_qty, position.quantity, position.avg_px_open = 12, 11.5, 101
        strategy.on_bar(bar(settings, 2, (101, 102, 100, 101, 1)))
        self.assertEqual(submitted[-2:], [("MODIFY", "T1", 2.4, 116.15), ("MODIFY", "T2", 2.4, 131.3)])
        t1.filled_qty = 2.4
        t2.price, t2.leaves_qty = 131.3, 2.4
        working.remove(t1)
        position.quantity = 9.6
        strategy.on_bar(bar(settings, 3, (101, 102, 100, 101, 1)))
        self.assertEqual(len(submitted), 4)
        strategy.on_bar(bar(settings, 4, (94, 95, 93, 94, 1)))
        self.assertEqual(submitted[-1], ("CANCEL", "T2"))
        working.clear()
        position.quantity = 9.2
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="T2"))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 9.2, True))

    def test_runtime_stop_waits_for_inflight_entry_and_two_targets(self):
        settings = config(source_stop_pct=20.0)
        strategy, submitted, positions, working, inflight = harness(settings)
        strategy._signal = SimpleNamespace(update=lambda *_: (False, False))
        positions.append(SimpleNamespace(side=PositionSide.LONG, quantity=1.5, avg_px_open=100))
        entry = SimpleNamespace(client_order_id="E1", is_reduce_only=False, tags=[])
        inflight.append(entry)
        working.extend(SimpleNamespace(client_order_id=f"T{i}", is_reduce_only=True, tags=[f"source-tp:{i}:E1"])
                       for i in (1, 2))
        strategy.on_bar(bar(settings, 0, (90, 91, 89, 90, 1)))
        self.assertEqual(submitted, [("CANCEL", "T1"), ("CANCEL", "T2")])
        working.clear()
        inflight.clear()
        working.append(entry)
        strategy.on_order_accepted(SimpleNamespace(instrument_id=settings.instrument_id))
        self.assertEqual(submitted[-1], ("CANCEL", "E1"))
        strategy.cache.order = lambda _: entry
        working.clear()
        positions[0].quantity = 1.8
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="E1"))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1.8, True))

    def test_native_factory_builds_two_unlinked_reduce_only_limits(self):
        from nautilus_trader.common.component import TestClock
        from nautilus_trader.common.factories import OrderFactory
        from nautilus_trader.model.enums import ContingencyType
        from nautilus_trader.model.identifiers import PositionId, StrategyId, TraderId
        from nautilus_trader.model.objects import Price, Quantity

        settings = config()
        strategy, submitted, positions, _, _ = harness(settings)
        strategy.order_factory = OrderFactory(TraderId("UNIT-001"), StrategyId("unit-001"), TestClock())
        strategy.instrument.make_price = lambda price: Price.from_str(f"{price:.2f}")
        strategy.instrument.make_qty = lambda raw, *, round_down: Quantity.from_str(f"{raw:.2f}")
        strategy.cache.order = lambda _: SimpleNamespace(filled_qty=Quantity.from_str("10.00"))
        strategy.cache.orders_for_position = lambda _: []
        strategy._signal = SimpleNamespace(update=lambda *_: (False, False))
        positions.append(SimpleNamespace(id=PositionId("P-1"), opening_order_id="E1", side=PositionSide.LONG,
                                         quantity=Quantity.from_str("10.00"), avg_px_open=100))
        strategy.on_bar(bar(settings, 0, (95, 96, 94, 95, 1)))
        self.assertEqual(len(submitted), 2)
        self.assertEqual([order.tags for order in submitted], [["source-tp:1:E1"], ["source-tp:2:E1"]])
        for order, price in zip(submitted, [115, 130]):
            self.assertTrue(order.is_reduce_only)
            self.assertEqual(order.contingency_type, ContingencyType.NO_CONTINGENCY)
            self.assertEqual(float(order.price), price)
            self.assertEqual(float(order.quantity), 2)
