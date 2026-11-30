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
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            order=lambda _id: SimpleNamespace(is_reduce_only=True, tags=["source-exit"]),
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            stop_market=lambda **kwargs: ("STOP_MARKET", kwargs["order_side"], kwargs["quantity"], kwargs["trigger_price"], kwargs["reduce_only"]),
            limit=lambda **kwargs: ("LIMIT", kwargs["order_side"], kwargs["quantity"], kwargs["price"], kwargs["reduce_only"]),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in (
        "on_reset", "on_bar", "_process_bar", "_submit_entry", "_state", "_reconcile", "_cancel",
        "on_order_accepted", "on_order_canceled", "on_order_rejected", "on_position_closed",
        "on_position_opened", "on_position_changed",
    ):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 1800000000000,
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
    def test_discovery_source_stop_distance_and_cash(self):
        instance = Strategy(config())
        self.assertEqual(instance.config.source_stop_pct, 2.1)
        self.assertEqual(instance.config.entry_cash, 10000)
        self.assertEqual(instance.config.order_fraction, 0.99)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        self.assertEqual(manifest["required_order_types"], ["MARKET", "STOP_MARKET"])

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(10000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_first_fill_has_no_stop_later_buy_arms_native_exit(self, approved, snapshot):
        from math import sin

        settings = config()
        strategy, submitted, positions, working, _ = harness(settings)
        oscillator = MOD.BtcSignal(settings)
        for i in range(102):
            close = 100 + 4*sin(i/3) + 8*sin(i/15)
            volume = 10 + i % 7
            self.assertEqual(oscillator.update(close+1, close-1, close, volume),
                             (i in (54, 72), i == 101), i)
            strategy.on_bar(bar(settings, i, (close, close+1, close-1, close, volume)))
            if i == 54:
                self.assertEqual(len(submitted), 1)
                self.assertEqual(submitted[0], ("MARKET", OrderSide.BUY, int(990000/close)/100, False))
                positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=89, quantity=0.7))
                strategy.on_position_opened(SimpleNamespace(instrument_id=settings.instrument_id))
                self.assertEqual(len(submitted), 1)
            if i == 72:
                self.assertEqual(submitted[-1], ("STOP_MARKET", OrderSide.SELL, 0.7, 87.13, True))
                working.append(SimpleNamespace(is_reduce_only=True, client_order_id="S1",
                    tags=["source-exit"], trigger_price=87.13, leaves_qty=0.7))
        self.assertEqual(submitted[-1], ("CANCEL", "S1"))
        positions[0].quantity = 0.5
        working.clear()
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S1"))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.5, True))
        self.assertEqual(snapshot.call_count, 1)

    def test_risk_exit_waits_for_working_entry_and_new_protection(self):
        settings = config()
        strategy, submitted, positions, working, inflight = harness(settings)
        positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=0.5))
        entry = SimpleNamespace(is_reduce_only=False, client_order_id="E1")
        inflight.append(entry)
        working.append(SimpleNamespace(is_reduce_only=True, client_order_id="S1", tags=["source-exit"]))
        strategy.on_bar(bar(settings, 0, (90, 91, 89, 90, 10)))
        self.assertEqual(submitted, [("CANCEL", "S1")])
        inflight.clear()
        working.append(entry)
        strategy.on_order_accepted(SimpleNamespace(instrument_id=settings.instrument_id))
        self.assertEqual(submitted[-1], ("CANCEL", "E1"))
        working.clear()
        positions[0].quantity = 0.8
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S1"))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.8, True))

    def test_stop_quantity_changes_wait_for_cancel_before_replacing(self):
        settings = config()
        strategy, submitted, positions, working, _ = harness(settings)
        strategy._source_trigger = 97.9
        positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=0.8))
        working.append(SimpleNamespace(is_reduce_only=True, client_order_id="S1", tags=["source-exit"],
                                       trigger_price=97.9, leaves_qty=0.5))
        event = SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S1")
        strategy.on_position_changed(event)
        strategy.on_position_changed(event)
        self.assertEqual(submitted, [("CANCEL", "S1")])
        working.clear()
        positions[0].quantity = 0.7
        strategy.on_order_canceled(event)
        self.assertEqual(submitted[-1], ("STOP_MARKET", OrderSide.SELL, 0.7, 97.9, True))
