import contextlib
from datetime import datetime, timedelta, timezone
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

from strategies.madri import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
BASE_NS = 1735689600000000000  # 2025-01-01 00:00 UTC
BAR_NS = 3600000000000


def config(**overrides):
    values = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    return module.RsiBollingerCoupledCrossConfig(**(values | overrides))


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
            multiplier=2, min_quantity=0.01, min_notional=1, price_increment=0.01,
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
            setattr(self, name, MethodType(getattr(module.RsiBollingerCoupledCross, name), self))
        self.on_reset()
        self._signals = signals
        if isinstance(signals, SimpleNamespace):
            signals.source_notional = lambda equity, price, multiplier: equity * cfg.leverage * cfg.order_fraction
        for name in ("_eligible_position", "_close_partial"):
            if hasattr(module.RsiBollingerCoupledCross, name):
                setattr(self, name, MethodType(getattr(module.RsiBollingerCoupledCross, name), self))

    def on_bar(self, item):
        self.current_ns = item.ts_event
        module.RsiBollingerCoupledCross.on_bar(self, item)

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
        self.assertIs(type(instance), module.RsiBollingerCoupledCross)
        self.assertIs(descriptor.config_cls, module.RsiBollingerCoupledCrossConfig)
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
        harness = Harness(config(order_fraction=0.25, stop_loss_pct=10), signals)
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

    def test_source_flatten_protects_partial_fill_during_cancel(self):
        targets = iter((1, 0))
        signals = SimpleNamespace(update=lambda _: next(targets), exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0)
        harness = Harness(config(order_fraction=0.25), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()), contextlib.redirect_stdout(io.StringIO()):
            harness.on_bar(bar(1,100,101,99,100))
            harness.positions[:] = [SimpleNamespace(id="O1", ts_opened=BASE_NS+BAR_NS, is_long=True, avg_px_open=100, quantity=Decimal("0.30"))]
            harness.on_bar(bar(2,100,101,99,100))
        self.assertEqual(harness.events[-2:], [("cancel_request","O1"),("submit","O2",OrderSide.SELL,Decimal("0.30"),True)])


class WarmupRequestTests(unittest.TestCase):
    """检查实际启动请求及历史数据处理，不以仅检查默认天数代替预热就绪。"""

    NOW = datetime(2026, 1, 10, tzinfo=timezone.utc)

    def request_start(self, settings):
        requests = []
        subscriptions = []
        # 仅截获历史请求边界，on_start 本身使用真实策略实现。
        startup = SimpleNamespace(
            config=settings,
            cache=SimpleNamespace(instrument=lambda _: SimpleNamespace(is_inverse=False)),
            clock=SimpleNamespace(utc_now=lambda: self.NOW),
            request_bars=lambda kind, **kwargs: requests.append((kind, kwargs)),
            subscribe_bars=subscriptions.append,
        )
        module.RsiBollingerCoupledCross.on_start(startup)
        self.assertEqual(subscriptions, [settings.bar_type])
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], settings.bar_type)
        return requests[0][1]["start"]

    def test_default_history_covers_indicator_comparison(self):
        settings = config()
        self.assertEqual(settings.warmup_days, 7)
        self.assertEqual(self.NOW - self.request_start(settings), timedelta(days=7))

    def test_legacy_five_day_floor_extends_for_full_band_window(self):
        self.assertEqual(
            self.NOW - self.request_start(config(warmup_days=5)),
            timedelta(hours=151),
        )

    def test_request_uses_actual_bar_duration(self):
        scenarios = (
            ("4-HOUR", timedelta(hours=604)),
            ("1-DAY", timedelta(days=151)),
            ("15-MINUTE", timedelta(hours=37, minutes=45)),
        )
        for interval, expected in scenarios:
            with self.subTest(interval=interval):
                kind = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{interval}-LAST-EXTERNAL")
                settings = config(bar_type=kind, warmup_days=1)
                self.assertEqual(self.NOW - self.request_start(settings), expected)

    def test_request_also_covers_rsi_seed_price(self):
        settings = config(band_length=2, rsi_length=200, warmup_days=5)
        self.assertEqual(self.NOW - self.request_start(settings), timedelta(hours=202))

    def test_mid_bar_start_still_covers_complete_hourly_samples(self):
        self.NOW = self.NOW.replace(hour=12, minute=30)
        settings = config(warmup_days=5)
        start = self.request_start(settings)
        # 模拟 provider 按开盘时间过滤，并且只返回已经收盘的小时 K 线。
        first_open = start.replace(minute=0, second=0, microsecond=0)
        if first_open < start:
            first_open += timedelta(hours=1)
        complete_bars = 0
        while first_open + timedelta(hours=1) <= self.NOW:
            complete_bars += 1
            first_open += timedelta(hours=1)
        self.assertGreaterEqual(complete_bars, settings.band_length)

    def test_longer_user_history_remains_a_floor(self):
        settings = config(warmup_days=10)
        self.assertEqual(self.NOW - self.request_start(settings), timedelta(days=10))

    def test_requested_complete_history_initializes_previous_comparison(self):
        for band_length, rsi_length in ((150, 2), (2, 200)):
            with self.subTest(band_length=band_length, rsi_length=rsi_length):
                settings = config(band_length=band_length, rsi_length=rsi_length, warmup_days=5)
                start = self.request_start(settings)
                strategy = module.RsiBollingerCoupledCross(settings)
                step_ns = int(settings.bar_type.spec.timedelta.value)
                history_bars = int((self.NOW - start).total_seconds() * 1_000_000_000) // step_ns
                first_ns = int(start.timestamp() * 1_000_000_000)
                # 按启动请求窗口生成完整的真实 Bar，让策略自己的 RSI/布林逻辑处理。
                for index in range(history_bars):
                    price = 100 + (index % 19) / 10
                    stamp = first_ns + (index + 1) * step_ns
                    item = Bar(
                        settings.bar_type,
                        Price.from_str(f"{price - .05:.4f}"),
                        Price.from_str(f"{price + .2:.4f}"),
                        Price.from_str(f"{price - .2:.4f}"),
                        Price.from_str(f"{price:.4f}"),
                        Quantity.from_str("100.0000"),
                        stamp, stamp,
                    )
                    strategy.on_historical_data(item)
                self.assertEqual(len(strategy._signals.prices), band_length)
                self.assertIsNotNone(strategy._signals.previous)


class SourceTraceTests(unittest.TestCase):
    def test_coupled_crosses_use_marketable_stop_prices(self):
        s = module.Signal(config(band_length=6))
        values = iter([50]*5+[20,60,85,20])
        s.rsi.update = lambda _:next(values)
        trace = [s.update(bar(i,p,p,p,p)) for i,p in enumerate([100,100,100,100,100,90,100,150,100])]
        self.assertEqual(trace,[None,None,None,None,None,None,1,None,-1])
