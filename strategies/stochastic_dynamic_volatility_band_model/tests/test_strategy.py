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
from nautilus_trader.test_kit.providers import TestInstrumentProvider

from strategies.stochastic_dynamic_volatility_band_model import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
BASE_NS = 1735828200000000000  # 2025-01-02 09:30 纽约时段
BAR_NS = 86400000000000


def config(**overrides):
    values = json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    return module.StockBandReturnWithSignalExpiryConfig(**(values | overrides))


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
            setattr(self, name, MethodType(getattr(module.StockBandReturnWithSignalExpiry, name), self))
        self.on_reset()
        self._signals = signals
        if isinstance(signals, SimpleNamespace):
            signals.source_notional = lambda equity, price, multiplier: equity * cfg.leverage * cfg.order_fraction
        for name in ("_eligible_position", "_close_partial"):
            if hasattr(module.StockBandReturnWithSignalExpiry, name):
                setattr(self, name, MethodType(getattr(module.StockBandReturnWithSignalExpiry, name), self))

    def on_bar(self, item):
        self.current_ns = item.ts_event
        module.StockBandReturnWithSignalExpiry.on_bar(self, item)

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
        self.assertIs(type(instance), module.StockBandReturnWithSignalExpiry)
        self.assertIs(descriptor.config_cls, module.StockBandReturnWithSignalExpiryConfig)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        preset = json.loads((PACKAGE / "configs/default.json").read_text())
        self.assertEqual(module.STRATEGY_SLUG, manifest["slug"])
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(set(definitions), set(preset["strategy"]))
        self.assertFalse(definitions["max_total_exposure_fraction"]["editable"])
        self.assertTrue(definitions["max_equivalent_leverage"]["editable"])
        self.assertEqual(manifest["distribution"], "all")

    def test_live_bar_sizing_emits_auditable_approval(self):
        signals = SimpleNamespace(update=lambda *_, **__: 1, exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0)
        harness = Harness(config(order_fraction=0.25), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot()) as reader:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                harness.on_bar(bar(1, 100, 101, 99, 100))
        self.assertEqual(harness.events, [("submit", "O1", OrderSide.BUY, Decimal("1.00"), False)])
        reader.assert_called_once_with(
            harness.portfolio, harness.cache, [harness.config.instrument_id], fallback_price=100.0,
        )
        line, = out.getvalue().splitlines()
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["strategy_slug"], module.STRATEGY_SLUG)
        self.assertEqual(payload["context"]["actual_notional"], 200.0)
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
            self.assertEqual(harness._qty(100), Decimal("1.00"))

    def test_unsettled_entry_cancels_once_and_partial_fill_uses_actual_position(self):
        signals = SimpleNamespace(update=lambda *_, **__: 1, exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0)
        harness = Harness(config(order_fraction=0.25, stop_loss_pct=10), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot(2000)):
            harness.on_bar(bar(1, 100, 101, 99, 100))
            harness.on_bar(bar(2, 100, 101, 99, 100))
            order = harness.orders[-1]
            # 部分成交与撤单交错时，原委托仍工作，暂停任何新单。
            harness.positions[:] = [SimpleNamespace(id="O1", ts_opened=0, is_long=True, avg_px_open=100, quantity=Decimal("1"))]
            harness.on_bar(bar(3, 100, 101, 90, 92))
            self.assertEqual(harness.events[-2], ("cancel_request", "O1"))
            self.assertEqual(harness.events[-1], ("submit", "O2", OrderSide.SELL, Decimal("1"), True))
            # 撤单未确认时先保护已成交仓位，下一根仍不能重复发送平仓单。
            harness.on_bar(bar(4, 92, 94, 91, 93))
            self.assertEqual(len(harness.events), 3)
            harness.fill(timestamp=bar(3, 100, 101, 90, 92).ts_event, price=92)
            # 撤单确认前再次成交，恢复后的价格未触及止损也继续平掉实际余量。
            harness.positions[:] = [SimpleNamespace(id="O1", ts_opened=0, is_long=True, avg_px_open=100, quantity=Decimal("1"))]
            order.is_closed = True
            harness.on_bar(bar(5, 93, 94, 92, 94))
        self.assertEqual(harness.events[-1], ("submit", "O3", OrderSide.SELL, Decimal("1"), True))

    def test_denial_does_not_repeat_unmodified_signal(self):
        targets = iter((1, 1, None, 1))
        harness = Harness(config(order_fraction=0.25), SimpleNamespace(update=lambda *_, **__: next(targets), exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0))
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
        signals = SimpleNamespace(update=lambda *_, **__: next(targets), exit_side=0, exit_sides=(), position_exit=lambda *_: False, protection_hit=lambda *_: False, partial=False, flatten=False, risk_multiplier=1.0)
        harness = Harness(config(order_fraction=0.25), signals)
        with patch.object(module, "account_exposure_snapshot", return_value=snapshot(2000)), contextlib.redirect_stdout(io.StringIO()):
            harness.on_bar(bar(1,100,101,99,100))
            harness.positions[:] = [SimpleNamespace(id="O1", ts_opened=BASE_NS+BAR_NS, is_long=True, avg_px_open=100, quantity=Decimal("1"))]
            harness.on_bar(bar(2,100,101,99,100))
        self.assertEqual(harness.events[-2:], [("cancel_request","O1"),("submit","O2",OrderSide.SELL,Decimal("1"),True)])


class SourceTraceTests(unittest.TestCase):
    def test_long_cross_then_count_from_signal_not_actual_fill(self):
        s=module.Signal(config(length=5,exit_bars=2))
        for i,p in enumerate([100,100,100,100,80]):
            self.assertIsNone(s.update(bar(i,p,p,p,p)))
        self.assertEqual(s.update(bar(5,100,100,100,100)),1)
        self.assertIsNone(s.update(bar(6,100,100,100,100)))
        self.assertEqual(s.exit_sides,())
        self.assertIsNone(s.update(bar(7,100,100,100,100)))
        self.assertEqual(s.exit_sides,(1,))


class WarmupRequestTests(unittest.TestCase):
    """日线预热按已完成股票交易日请求，配置天数仍是历史下限。"""

    @staticmethod
    def request_start(settings, now, instrument=None):
        requested = []
        subscriptions = []
        stock = instrument or TestInstrumentProvider.equity('SPY:ARCA', 'ALPACA')
        strategy = SimpleNamespace(
            config=settings,
            cache=SimpleNamespace(instrument=lambda _: stock),
            clock=SimpleNamespace(utc_now=lambda: now),
            request_bars=lambda bar_type, *, start: requested.append((bar_type, start)),
            subscribe_bars=subscriptions.append,
        )
        # 只隔离缓存/请求边界，真实on_start执行窗口选择。
        module.StockBandReturnWithSignalExpiry.on_start(strategy)
        assert subscriptions == [settings.bar_type]
        assert requested[0][0] == settings.bar_type
        return requested[0][1]

    def test_monday_request_covers_five_complete_sessions_before_first_live(self):
        settings = config()
        now = datetime(2026, 11, 9, 5, tzinfo=timezone.utc)
        start = self.request_start(settings, now)
        # 跨越11月夏令时切换，最早session纽约午夜应稳定换算为UTC 04:00。
        self.assertEqual(start, datetime(2026, 10, 29, 4, tzinfo=timezone.utc))
        self.assertLess(start, now - timedelta(days=settings.warmup_days))
        self.assertEqual(settings.warmup_days, 5)
        history = [('2026-11-02', 100), ('2026-11-03', 100), ('2026-11-04', 100),
                   ('2026-11-05', 100), ('2026-11-06', 90)]
        from zoneinfo import ZoneInfo
        strategy = module.StockBandReturnWithSignalExpiry(settings)
        for i, (day, price) in enumerate(history):
            stamp = datetime.fromisoformat(day).replace(tzinfo=ZoneInfo('America/New_York')).astimezone(timezone.utc)
            self.assertGreaterEqual(stamp, start)
            item = bar(i, price, price, price, price)
            item = Bar(item.bar_type, item.open, item.high, item.low, item.close, item.volume,
                       int(stamp.timestamp()) * 1_000_000_000, int(stamp.timestamp()) * 1_000_000_000)
            strategy.on_historical_data(item)
        self.assertEqual(len(strategy._signals.prices), settings.length)
        self.assertIsNotNone(strategy._signals.previous)
        live = bar(5, 95, 95, 95, 95)
        live_stamp = int(now.timestamp()) * 1_000_000_000
        live = Bar(live.bar_type, live.open, live.high, live.low, live.close, live.volume,
                   live_stamp, live_stamp)
        self.assertEqual(strategy._signal(live), 1)

    def test_length_change_expands_request_and_calendar_days_remain_lower_bound(self):
        now = datetime(2026, 11, 9, 5, tzinfo=timezone.utc)
        self.assertEqual(self.request_start(config(length=10), now),
                         datetime(2026, 10, 22, 4, tzinfo=timezone.utc))
        self.assertEqual(self.request_start(config(warmup_days=50), now), now - timedelta(days=50))

    def test_regular_holidays_and_known_extra_closure_do_not_count_as_sessions(self):
        # 预期从固定日历样本独立列出；半日市仍提供完整一根日线。
        scenarios = (
            ('2026-11-30T05:00:00+00:00', '2026-11-18T05:00:00+00:00'),  # 感恩节
            ('2026-12-28T05:00:00+00:00', '2026-12-16T05:00:00+00:00'),  # 圣诞节
            ('2026-04-06T04:00:00+00:00', '2026-03-25T04:00:00+00:00'),  # Good Friday
            ('2026-06-22T04:00:00+00:00', '2026-06-10T04:00:00+00:00'),  # Juneteenth
            ('2025-01-13T05:00:00+00:00', '2024-12-31T05:00:00+00:00'),  # 已知全国哀悼休市
        )
        for started, expected in scenarios:
            with self.subTest(started=started):
                self.assertEqual(self.request_start(config(), datetime.fromisoformat(started)),
                                 datetime.fromisoformat(expected))
        # 周六元旦不会把前一年12月31日当成NYSE补休日。
        self.assertEqual(self.request_start(config(length=2, multiplier=0.5, warmup_days=1),
                                            datetime(2022, 1, 3, 5, tzinfo=timezone.utc)),
                         datetime(2021, 12, 28, 5, tzinfo=timezone.utc))

    def test_other_periods_and_continuous_markets_use_actual_bar_duration(self):
        now = datetime(2026, 11, 9, 5, tzinfo=timezone.utc)
        hourly = config(bar_type=BarType.from_str('SPY:ARCA.ALPACA-1-HOUR-LAST-EXTERNAL'),
                        length=240, warmup_days=1)
        self.assertEqual(self.request_start(hourly, now), now - timedelta(hours=241))
        crypto = TestInstrumentProvider.btcusdt_binance()
        continuous = config(instrument_id=crypto.id,
                            bar_type=BarType.from_str(f'{crypto.id}-1-DAY-LAST-EXTERNAL'),
                            warmup_days=1)
        self.assertEqual(self.request_start(continuous, now, crypto), now - timedelta(days=6))
