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
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    strategy.cache.order = lambda _id: None
    for name in (
        "on_reset", "on_bar", "_process_bar", "_submit_entry", "_state", "_reconcile", "_cancel",
        "on_order_accepted", "on_order_canceled", "on_order_rejected", "_stop_hit",
        "on_position_closed", "on_position_opened", "on_position_changed",
    ):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy._direction = Strategy._direction
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 3600000000000,
        open=opening, high=high, low=low, close=close, volume=volume,
    )


from datetime import datetime, timezone


def stamp(day, hour):
    return int(datetime(2026, 1, day, hour, tzinfo=timezone.utc).timestamp()) * 1_000_000_000


def session_bar(settings, day, hour, price, *, raw=False):
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=stamp(day, hour + 1) - (1_000_000 if raw else 0),
        high=price + 1, low=price - 1, close=price,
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
                    strategy._submit_entry(100.0, OrderSide.BUY)
                event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
                self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
                self.assertEqual(event["error"]["effect"], "known_no_effect")
                self.assertFalse(event["error"]["retry_safe"])
                self.assertEqual(event["error"]["recovery"], "correct_input")
                self.assertFalse(submitted)


class ContractTest(unittest.TestCase):
    def test_discovery_uses_weekday_session_and_inverse_default(self):
        instance = Strategy(config())
        self.assertTrue(instance.config.inverse)
        self.assertEqual(instance.config.entry_start_minute, 600)
        self.assertEqual(instance.config.entry_end_minute, 1140)
        with self.assertRaises(ValueError):
            Strategy(config(entry_start_minute=1200))

    def test_entry_window_end_weekend_and_block_window(self):
        for day, hour, should_trade in ((5, 9, False), (5, 10, True), (5, 18, True),
                                        (5, 19, False), (9, 10, True), (10, 10, False)):
            with self.subTest(day=day, hour=hour):
                oscillator = MOD.T3SessionBreakout(config(t3_length=2))
                oscillator.update(101, 99, 100, stamp(day, hour - 1))
                self.assertEqual(oscillator.update(105, 103, 104, stamp(day, hour)), -1 if should_trade else 0)
        blocked = MOD.T3SessionBreakout(config(t3_length=2, blocked_start_minute=600, blocked_end_minute=615))
        blocked.update(101, 99, 100, stamp(5, 9))
        self.assertEqual(blocked.update(105, 103, 104, stamp(5, 10)), 0)

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_raw_and_normalized_same_open_bar_deduplicate_and_reverse(self, approved, snapshot):
        settings = config(t3_length=2)
        strategy, submitted, positions, _, _ = harness(settings)
        strategy.on_bar(session_bar(settings, 5, 9, 100))
        self.assertFalse(submitted)
        strategy.on_bar(session_bar(settings, 5, 10, 104, raw=True))
        self.assertEqual(submitted, [("MARKET", OrderSide.SELL, 1, False)])
        # 同一根的右边界表示到达，不能覆盖已消费的 K 线或重复下单。
        strategy.on_bar(session_bar(settings, 5, 10, 96))
        self.assertEqual(submitted, [("MARKET", OrderSide.SELL, 1, False)])
        positions.append(SimpleNamespace(side=PositionSide.SHORT, avg_px_open=104, quantity=1))
        strategy.on_bar(session_bar(settings, 5, 11, 99))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.BUY, 1, True))
        positions.clear()
        strategy.on_position_closed(SimpleNamespace(instrument_id=settings.instrument_id))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.BUY, 1, False))
        self.assertEqual(snapshot.call_count, 2)
