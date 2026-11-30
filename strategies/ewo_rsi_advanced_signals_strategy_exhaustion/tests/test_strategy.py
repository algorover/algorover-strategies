import contextlib
from decimal import Decimal, ROUND_DOWN
import io
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ewo_rsi_advanced_signals_strategy_exhaustion import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
BASE_NS = 1735689600000000000  # 2025-01-01 00:00 UTC
BAR_NS = 900000000000


def config(**overrides):
    values = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    return module.EwoRsiAdvancedSignalsStrategyExhaustionConfig(**(values | overrides))


def bar(index, opened, high, low, close, volume=10):
    return Bar(
        config().bar_type, *(Price.from_str(f"{value:.2f}") for value in (opened, high, low, close)),
        Quantity.from_str(f"{volume:.3f}"), BASE_NS + index * BAR_NS, BASE_NS + index * BAR_NS,
    )


class Harness:
    """用明确的订单、持仓和回调状态验证策略入口，成交由测试注入。"""

    def __init__(self, cfg, signals):
        self.config = cfg
        self.instrument = SimpleNamespace(
            multiplier=2, min_quantity=0.01, min_notional=1,
            make_qty=lambda qty, round_down: Decimal(str(qty)).quantize(Decimal("0.01"), rounding=ROUND_DOWN),
        )
        self.id = "test-strategy"
        self.portfolio = object()
        self.positions = []
        self.orders = []
        self.events = []
        self.sequence = 0
        self.current_ns = 0
        self.submit_times = {}
        self.cache = SimpleNamespace(
            positions_open=lambda **_: self.positions,
            orders_open=lambda **_: [order for order in self.orders if not order.is_closed],
            orders_inflight=lambda **_: [],
        )
        self.order_factory = SimpleNamespace(market=self.market)
        for name in ("_signal", "_positions", "_working", "_stop_hit", "_qty", "_enter",
                     "on_position_closed", "on_order_denied", "on_order_rejected", "on_reset"):
            setattr(self, name, MethodType(getattr(module.EwoRsiAdvancedSignalsStrategyExhaustion, name), self))
        self.on_reset()
        self._signals = signals

    def on_bar(self, item):
        self.current_ns = item.ts_event
        module.EwoRsiAdvancedSignalsStrategyExhaustion.on_bar(self, item)

    def market(self, instrument_id, order_side, quantity):
        self.sequence += 1
        return SimpleNamespace(
            client_order_id=f"O{self.sequence}", side=order_side, quantity=quantity,
            is_closed=False, is_reduce_only=False, is_pending_cancel=False,
        )

    def submit_order(self, order):
        self.orders.append(order)
        self.submit_times[order.client_order_id] = self.current_ns
        self.events.append(("submit", order.client_order_id, order.side, order.quantity, False))

    def cancel_order(self, order):
        order.is_pending_cancel = True
        self.events.append(("cancel_request", order.client_order_id))

    def close_position(self, position, *, reduce_only):
        order = self.market(self.config.instrument_id, OrderSide.SELL if position.is_long else OrderSide.BUY,
                            position.quantity)
        order.is_reduce_only = reduce_only
        self.orders.append(order)
        self.submit_times[order.client_order_id] = self.current_ns
        self.events.append(("submit", order.client_order_id, order.side, order.quantity, reduce_only))

    def fill(self, *, timestamp, price):
        order = self.orders[-1]
        assert self.submit_times[order.client_order_id] == timestamp
        order.is_closed = True
        self.events.append(("fill", order.client_order_id, timestamp, price, order.quantity, order.is_reduce_only))
        if order.is_reduce_only:
            position_id = self.positions[0].id
            self.positions.clear()
            self.on_position_closed(SimpleNamespace(instrument_id=self.config.instrument_id, position_id=position_id))
        else:
            self.positions[:] = [SimpleNamespace(
                id=order.client_order_id, is_long=order.side == OrderSide.BUY, avg_px_open=price, quantity=order.quantity,
            )]


def snapshot(equity=1000, gross=0, reserved=0):
    return SimpleNamespace(
        current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )


class RuntimeContractTests(unittest.TestCase):
    def test_discovery_and_declarations(self):
        descriptor = resolve_strategy(PACKAGE.name, strategies_root=PACKAGE.parent)
        instance = descriptor.strategy_cls(config())
        self.assertIs(type(instance), module.EwoRsiAdvancedSignalsStrategyExhaustion)
        self.assertIs(descriptor.config_cls, module.EwoRsiAdvancedSignalsStrategyExhaustionConfig)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        preset = json.loads((PACKAGE / "configs/default.json").read_text())
        self.assertEqual(module.STRATEGY_SLUG, manifest["slug"])
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(set(definitions), set(preset["strategy"]))
        self.assertFalse(definitions["max_total_exposure_fraction"]["editable"])
        self.assertTrue(definitions["max_equivalent_leverage"]["editable"])
        self.assertEqual(manifest["distribution"], "all")

    def test_live_bar_sizing_emits_auditable_approval(self):
        signals = SimpleNamespace(update=lambda _: 1, exit_side=0, exit_sides=())
        harness = Harness(config(order_fraction=0.25), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()) as reader:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                harness.on_bar(bar(1, 100, 101, 99, 100))
        self.assertEqual(harness.events, [("submit", "O1", OrderSide.BUY, Decimal("1.25"), False)])
        reader.assert_called_once_with(
            harness.portfolio, harness.cache, [harness.config.instrument_id], fallback_price=100.0,
        )
        line, = out.getvalue().splitlines()
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["strategy_slug"], module.STRATEGY_SLUG)
        self.assertEqual(payload["context"]["actual_notional"], 250.0)
        self.assertEqual(payload["context"]["current_equity"], 1000.0)
        self.assertEqual(payload["context"]["current_gross_exposure"], 0.0)
        self.assertEqual(payload["context"]["reserved_open_order_exposure"], 0.0)

    def test_equity_cap_counts_filled_and_reserved_exposure(self):
        harness = Harness(config(order_fraction=0.25), None)
        scenarios = ((1000, 800, 0, 1000), (1000, 0, 800, 1000), (800, 600, 50, 800))
        for equity, gross, reserved, maximum in scenarios:
            with self.subTest(equity=equity, gross=gross, reserved=reserved):
                out = io.StringIO()
                with patch.object(module, "account_exposure_snapshot",
                                  return_value=snapshot(equity, gross, reserved)), contextlib.redirect_stdout(out):
                    self.assertIsNone(harness._qty(100))
                line, = out.getvalue().splitlines()
                event = json.loads(line.removeprefix("EDGE_EVENT "))
                self.assertEqual(event["error"], {
                    "code": "order_sizing_exposure_limit_exceeded", "effect": "known_no_effect",
                    "retry_safe": False, "recovery": "correct_input",
                    "source_code": "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED",
                })
                self.assertEqual(event["context"]["maximum_notional"], maximum)
                self.assertEqual(event["context"]["current_gross_exposure"], gross)
                self.assertEqual(event["context"]["reserved_open_order_exposure"], reserved)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot(1000, 600, 50)):
            self.assertEqual(harness._qty(100), Decimal("1.25"))

    def test_unsettled_entry_cancels_once_and_partial_fill_uses_actual_position(self):
        signals = SimpleNamespace(update=lambda _: 1, exit_side=0, exit_sides=())
        harness = Harness(config(order_fraction=0.25), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
            harness.on_bar(bar(1, 100, 101, 99, 100))
            harness.on_bar(bar(2, 100, 101, 99, 100))
            order = harness.orders[-1]
            # 部分成交与撤单交错时，原委托仍工作，暂停任何新单。
            harness.positions[:] = [SimpleNamespace(id="O1", is_long=True, avg_px_open=100, quantity=Decimal("0.37"))]
            harness.on_bar(bar(3, 100, 101, 90, 92))
            self.assertEqual(harness.events[-2], ("cancel_request", "O1"))
            self.assertEqual(harness.events[-1], ("submit", "O2", OrderSide.SELL, Decimal("0.37"), True))
            # 撤单未确认时先保护已成交仓位，下一根仍不能重复发送平仓单。
            harness.on_bar(bar(4, 92, 94, 91, 93))
            self.assertEqual(len(harness.events), 3)
            harness.fill(timestamp=bar(3, 100, 101, 90, 92).ts_event, price=92)
            # 撤单确认前再次成交，恢复后的价格未触及止损也继续平掉实际余量。
            harness.positions[:] = [SimpleNamespace(id="O1", is_long=True, avg_px_open=100, quantity=Decimal("0.14"))]
            order.is_closed = True
            harness.on_bar(bar(5, 93, 94, 92, 94))
        self.assertEqual(harness.events[-1], ("submit", "O3", OrderSide.SELL, Decimal("0.14"), True))

    def test_denial_does_not_repeat_unmodified_signal(self):
        targets = iter((1, 1, None, 1))
        harness = Harness(config(order_fraction=0.25), SimpleNamespace(update=lambda _: next(targets), exit_side=0, exit_sides=()))
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
            harness.on_bar(bar(1, 100, 101, 99, 100))
            rejected = harness.orders[-1]
            rejected.is_closed = True
            harness.on_order_rejected(rejected)
            harness.on_bar(bar(2, 100, 101, 99, 100))
            harness.on_bar(bar(3, 100, 101, 99, 100))
            self.assertEqual(len(harness.events), 1)
            harness.on_bar(bar(4, 100, 101, 99, 100))
        self.assertEqual(len(harness.events), 2)


class SourceTraceTests(unittest.TestCase):
    CLOSES = (100, 99, 100, 99, 100, 98, 101, 98, 101)
    VOLUMES = (10, 10, 10, 1, 10, 20, 10, 10, 10)
    SETTINGS = dict(ewo_fast=1, ewo_slow=2, rsi_period=1, mfi_period=2, volume_period=2, breakout_period=1)

    def bars(self):
        return [bar(i, c, c + 1, c - 1, c, v)
                for i, (c, v) in enumerate(zip(self.CLOSES, self.VOLUMES, strict=True), 1)]

    def test_oscillators_volume_and_exhaustion_memory(self):
        signal = module.Signal(config(**self.SETTINGS))
        expected = (
            (None, None, None, False, False, None),
            (-0.5, 0.0, None, True, True, None),
            (0.5, 100.0, 100000 / 1990, True, False, 1),
            (-0.5, 0.0, 100000 / 1099, False, True, None),
            (0.5, 100.0, 100000 / 1099, True, False, None),
            (-1.0, 0.0, 100000 / 2960, True, True, -1),
            (1.5, 100.0, 101000 / 2970, False, True, None),
            (-1.5, 0.0, 101000 / 1990, True, True, None),
            (1.5, 100.0, 101000 / 1990, True, False, 1),
        )
        for item, row in zip(self.bars(), expected, strict=True):
            actual = signal.update(item)
            ewo, rsi, mfi, vol_ok, oversold, action = row
            self.assertEqual((signal.ewo, signal.rsi, signal.volume_ok, signal.oversold, actual),
                             (ewo, rsi, vol_ok, oversold, action))
            if mfi is None:
                self.assertIsNone(signal.mfi)
            else:
                self.assertAlmostEqual(signal.mfi, mfi)

    def test_order_trace_requires_distinct_direction_and_full_close(self):
        cfg = config(**self.SETTINGS, stop_loss_pct=50.0, order_fraction=0.25)
        harness = Harness(cfg, module.Signal(cfg))
        bars = self.bars()
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()) as exposure:
            for i, item in enumerate(bars[:6]):
                harness.on_bar(item)
                if i == 2:
                    harness.fill(timestamp=item.ts_event, price=99)
            self.assertEqual(exposure.call_count, 1)
            harness.fill(timestamp=bars[5].ts_event, price=101)
            self.assertFalse(harness.positions)
            harness.fill(timestamp=bars[5].ts_event, price=101)
            harness.on_bar(bars[6])
            harness.on_bar(bars[7])
        self.assertEqual(harness.events, [
            ("submit", "O1", OrderSide.BUY, Decimal("1.25"), False),
            ("fill", "O1", bars[2].ts_event, 99, Decimal("1.25"), False),
            ("submit", "O2", OrderSide.SELL, Decimal("1.25"), True),
            ("fill", "O2", bars[5].ts_event, 101, Decimal("1.25"), True),
            ("submit", "O3", OrderSide.SELL, Decimal("1.27"), False),
            ("fill", "O3", bars[5].ts_event, 101, Decimal("1.27"), False),
        ])
        self.assertFalse(harness.positions[0].is_long)
