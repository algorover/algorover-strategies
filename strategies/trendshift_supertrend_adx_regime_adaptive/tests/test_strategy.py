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

from strategies.trendshift_supertrend_adx_regime_adaptive import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
BASE_NS = 1735689600000000000  # 2025-01-01 00:00 UTC
BAR_NS = 3600000000000


def config(**overrides):
    values = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    return module.TrendshiftSupertrendAdxRegimeAdaptiveConfig(**(values | overrides))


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
            setattr(self, name, MethodType(getattr(module.TrendshiftSupertrendAdxRegimeAdaptive, name), self))
        self.on_reset()
        self._signals = signals
        for name in ("_eligible_position", "_close_partial"):
            if hasattr(module.TrendshiftSupertrendAdxRegimeAdaptive, name):
                setattr(self, name, MethodType(getattr(module.TrendshiftSupertrendAdxRegimeAdaptive, name), self))

    def on_bar(self, item):
        self.current_ns = item.ts_event
        module.TrendshiftSupertrendAdxRegimeAdaptive.on_bar(self, item)

    def market(self, instrument_id, order_side, quantity, reduce_only=False):
        self.sequence += 1
        return SimpleNamespace(
            client_order_id=f"O{self.sequence}", side=order_side, quantity=quantity,
            is_closed=False, is_reduce_only=reduce_only, is_pending_cancel=False,
        )

    def submit_order(self, order, position_id=None):
        self.orders.append(order)
        self.submit_times[order.client_order_id] = self.current_ns
        self.events.append(("submit", order.client_order_id, order.side, order.quantity, order.is_reduce_only))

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
            position = self.positions[0]
            if order.quantity < position.quantity:
                position.quantity -= order.quantity
                return
            position_id = position.id
            self.positions.clear()
            self.on_position_closed(SimpleNamespace(instrument_id=self.config.instrument_id, position_id=position_id))
        else:
            self.positions[:] = [SimpleNamespace(
                id=order.client_order_id, ts_opened=timestamp, is_long=order.side == OrderSide.BUY, avg_px_open=price, quantity=order.quantity,
            )]


def snapshot(equity=1000, gross=0, reserved=0):
    return SimpleNamespace(
        current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )


class RuntimeContractTests(unittest.TestCase):
    def test_discovery_and_declarations(self):
        descriptor = resolve_strategy(PACKAGE.name, strategies_root=PACKAGE.parent)
        instance = descriptor.strategy_cls(config())
        self.assertIs(type(instance), module.TrendshiftSupertrendAdxRegimeAdaptive)
        self.assertIs(descriptor.config_cls, module.TrendshiftSupertrendAdxRegimeAdaptiveConfig)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        preset = json.loads((PACKAGE / "configs/default.json").read_text())
        self.assertEqual(module.STRATEGY_SLUG, manifest["slug"])
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(set(definitions), set(preset["strategy"]))
        self.assertFalse(definitions["max_total_exposure_fraction"]["editable"])
        self.assertTrue(definitions["max_equivalent_leverage"]["editable"])
        self.assertEqual(manifest["distribution"], "all")

    def test_live_bar_sizing_emits_auditable_approval(self):
        signals = SimpleNamespace(update=lambda _: 1, exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0)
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
        harness = Harness(config(order_fraction=0.25), SimpleNamespace(risk_multiplier=1.0))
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
        signals = SimpleNamespace(update=lambda _: 1, exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0)
        harness = Harness(config(order_fraction=0.25), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()):
            harness.on_bar(bar(1, 100, 101, 99, 100))
            harness.on_bar(bar(2, 100, 101, 99, 100))
            order = harness.orders[-1]
            # 部分成交与撤单交错时，原委托仍工作，暂停任何新单。
            harness.positions[:] = [SimpleNamespace(id="O1", ts_opened=0, is_long=True, avg_px_open=100, quantity=Decimal("0.37"))]
            harness.on_bar(bar(3, 100, 101, 90, 92))
            self.assertEqual(harness.events[-2], ("cancel_request", "O1"))
            self.assertEqual(harness.events[-1], ("submit", "O2", OrderSide.SELL, Decimal("0.37"), True))
            # 撤单未确认时先保护已成交仓位，下一根仍不能重复发送平仓单。
            harness.on_bar(bar(4, 92, 94, 91, 93))
            self.assertEqual(len(harness.events), 3)
            harness.fill(timestamp=bar(3, 100, 101, 90, 92).ts_event, price=92)
            # 撤单确认前再次成交，恢复后的价格未触及止损也继续平掉实际余量。
            harness.positions[:] = [SimpleNamespace(id="O1", ts_opened=0, is_long=True, avg_px_open=100, quantity=Decimal("0.14"))]
            order.is_closed = True
            harness.on_bar(bar(5, 93, 94, 92, 94))
        self.assertEqual(harness.events[-1], ("submit", "O3", OrderSide.SELL, Decimal("0.14"), True))

    def test_denial_does_not_repeat_unmodified_signal(self):
        targets = iter((1, 1, None, 1))
        harness = Harness(config(order_fraction=0.25), SimpleNamespace(update=lambda _: next(targets), exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0))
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
    SETTINGS=dict(di_period=1,adx_smooth=1,atr_period=1,tight_factor=0.5,wide_factor=1.5)
    BARS=((100,101,99,100),(103,104,103,103),(104,109,104,108),
          (103,104,100,101),(106,108,106,107),(107,108,106,107),(107,109,106,108))

    def test_adx_regime_supertrend_and_risk_distance(self):
        signal=module.Signal(config(**self.SETTINGS))
        expected=((None,"neutral",101,-1,None),(100,"trending",101.5,1,1),
                  (100,"trending",103.5,1,None),(100,"trending",106,-1,-1),
                  (100,"trending",103.5,1,1),(0,"choppy",104,1,None))
        for i,(row,want) in enumerate(zip(self.BARS[:6],expected,strict=True),1):
            target=signal.update(bar(i,*row))
            adx,regime,line,side,action=want
            if adx is None:
                self.assertIsNone(signal.adx)
            else:
                self.assertAlmostEqual(signal.adx,adx)
            self.assertEqual((signal.regime,signal.trend.line,signal.trend.direction,target),(regime,line,side,action))
            if i==4:
                self.assertAlmostEqual(signal.risk_multiplier,0.202)
            if i==6:
                self.assertTrue(signal.is_choppy)
                self.assertEqual(signal.effective_factor,1.5)

    def test_order_sizing_matches_one_percent_stop_risk_then_flattens_on_chop(self):
        cfg=config(**self.SETTINGS,flatten_on_chop=True,stop_loss_pct=50)
        harness=Harness(cfg,module.Signal(cfg))
        bars=[bar(i,*row) for i,row in enumerate(self.BARS,1)]
        with patch.object(module,"account_exposure_snapshot",return_value=snapshot()) as exposure:
            for i,item in enumerate(bars[:6]):
                harness.on_bar(item)
                if i in (1,3,4,5):
                    harness.fill(timestamp=item.ts_event,price=bars[i+1].open.as_double())
                    if i in (3,4):
                        harness.fill(timestamp=item.ts_event,price=bars[i+1].open.as_double())
        self.assertEqual(exposure.call_count,3)
        self.assertEqual(harness.events,[
            ("submit","O1",OrderSide.BUY,Decimal("3.33"),False),
            ("fill","O1",bars[1].ts_event,104,Decimal("3.33"),False),
            ("submit","O2",OrderSide.SELL,Decimal("3.33"),True),
            ("fill","O2",bars[3].ts_event,106,Decimal("3.33"),True),
            ("submit","O3",OrderSide.SELL,Decimal("1.00"),False),
            ("fill","O3",bars[3].ts_event,106,Decimal("1.00"),False),
            ("submit","O4",OrderSide.BUY,Decimal("1.00"),True),
            ("fill","O4",bars[4].ts_event,107,Decimal("1.00"),True),
            ("submit","O5",OrderSide.BUY,Decimal("1.42"),False),
            ("fill","O5",bars[4].ts_event,107,Decimal("1.42"),False),
            ("submit","O6",OrderSide.SELL,Decimal("1.42"),True),
            ("fill","O6",bars[5].ts_event,107,Decimal("1.42"),True),
        ])
        self.assertFalse(harness.positions)

    def test_near_stop_rejects_oversized_source_request_and_time_limit(self):
        signal=module.Signal(config(**self.SETTINGS,risk_pct=50,max_hold_bars=2))
        bars=[bar(i,*row) for i,row in enumerate(self.BARS[:2],1)]
        self.assertIsNone(signal.update(bars[0]))
        self.assertEqual(signal.update(bars[1]),1)
        self.assertGreater(signal.risk_multiplier,1)
        harness=Harness(config(**self.SETTINGS,risk_pct=50),module.Signal(config(**self.SETTINGS,risk_pct=50)))
        out=io.StringIO()
        with patch.object(module,"account_exposure_snapshot",return_value=snapshot()), contextlib.redirect_stdout(out):
            harness.on_bar(bars[0])
            harness.on_bar(bars[1])
        self.assertFalse(harness.orders)
        event=json.loads(out.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["error"]["code"],"order_sizing_exposure_limit_exceeded")
        self.assertFalse(signal.position_exit(bars[0],object(),1))
        self.assertTrue(signal.position_exit(bars[1],object(),1))

    def test_trailing_stop_prior_level_and_target(self):
        signal=module.Signal(config(**self.SETTINGS,use_trailing=True))
        bars=[bar(i,*row) for i,row in enumerate(self.BARS[:4],1)]
        for item in bars[:2]:
            signal.update(item)
        long=SimpleNamespace(id="L",ts_opened=0,avg_px_open=103,is_long=True)
        self.assertFalse(signal.protection_hit(long,bars[1]))
        self.assertEqual(signal.active,(101.5,106))
        signal.update(bars[2])
        self.assertTrue(signal.protection_hit(long,bars[2]))
