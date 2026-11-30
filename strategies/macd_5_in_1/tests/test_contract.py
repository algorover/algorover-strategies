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
            limit=lambda **kwargs: ("LIMIT", kwargs["order_side"], kwargs["quantity"], kwargs["price"], kwargs.get("reduce_only", False)),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        modify_order=lambda order, *, quantity, price: submitted.append(
            ("MODIFY", order.client_order_id, quantity, price)
        ),
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in (
        "on_reset", "on_bar", "_process_bar", "_submit_entry", "_state", "_reconcile_exit",
        "on_order_accepted", "on_order_canceled", "on_order_cancel_rejected", "on_order_rejected", "on_position_changed",
    ):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 86400000000000,
        open=opening, high=high, low=low, close=close, volume=volume,
    )


CLOSES = [100, 100, 98, 96, 97, 100, 98, 96, 101, 103, 100]


def short_config(**values):
    return config(fast_length=2, slow_length=3, signal_length=2, filter_length=2,
                  rsi_length=2, **values)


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
    def test_selected_cross_preset_and_discovery_preserve_source_cash(self):
        instance = Strategy(config())
        # 达标参数组选中交叉模式；停用模式仍保留为独立的合法配置。
        self.assertEqual(instance.config.mode, "cross")
        self.assertEqual(Strategy(config(mode="disabled")).config.mode, "disabled")
        self.assertEqual(instance.config.entry_cash, 100.0)
        self.assertEqual(instance.config.order_fraction, 0.99)
        self.assertEqual(str(instance.config.bar_type).split("-")[-3], "DAY")
        with self.assertRaises(ValueError):
            Strategy(config(mode="all"))

    def test_each_mode_has_its_own_gates_and_equal_previous_is_no_signal(self):
        entry_indices = {
            "disabled": [], "cross": [4, 8], "overbought": [4],
            "close_ma": [4, 8], "ma_zone": [4, 8], "rsi_range": [4, 8],
        }
        for mode, enters in entry_indices.items():
            with self.subTest(mode=mode):
                oscillator = MOD.FiveMacdModes(short_config(mode=mode, rsi_low=0.0, rsi_high=100.0))
                events = [oscillator.update(close + 1, close - 1, close, 10) for close in CLOSES]
                self.assertEqual([i for i, event in enumerate(events) if event[0]], enters)
                self.assertEqual([i for i, event in enumerate(events) if event[1]], [] if mode == "disabled" else [6, 10])
                self.assertEqual(events[2], (False, False))  # MACD 差从 0 变负，旧参考不算下穿。
        limited = MOD.FiveMacdModes(short_config(mode="rsi_range", rsi_low=99.0, rsi_high=100.0))
        self.assertFalse(any(limited.update(c + 1, c - 1, c, 10)[0] for c in CLOSES))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(100, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_overbought_enters_cash_and_exits_after_cancel_race(self, approved, snapshot):
        settings = short_config(mode="overbought")
        strategy, submitted, positions, working, _ = harness(settings)
        for i, close in enumerate(CLOSES):
            strategy.on_bar(bar(settings, i, (close, close + 1, close - 1, close, 10)))
            if i < 4:
                self.assertFalse(submitted)
            if i == 4:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 1.02, False)])
                positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=97, quantity=0.8))
                working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
            if i == 6:
                self.assertEqual(submitted[-1], ("CANCEL", "E1"))
                positions[0].quantity = 0.9
                working.clear()
                strategy.cache.order = lambda _: SimpleNamespace(is_reduce_only=False)
                strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="E1"))
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.9, True))
                positions.clear()
        self.assertEqual(len(submitted), 3)
        self.assertEqual(snapshot.call_count, 1)

    def test_price_filters_preserve_current_and_prior_comparison_signs(self):
        # 用已知 MACD 历史制造同根严格下穿，只让本根收盘高于标准均线。
        for mode, expect_exit in (("close_ma", True), ("ma_zone", False)):
            with self.subTest(mode=mode):
                oscillator = MOD.FiveMacdModes(short_config(mode=mode))
                for close in [100, 100, 98, 96, 97, 100]:
                    oscillator.update(close, close, close, 10)
                oscillator._compares.clear()
                oscillator._filter_hi = SimpleNamespace(update=lambda *_: 95.0)
                oscillator._filter_low = SimpleNamespace(update=lambda *_: 95.0)
                self.assertEqual(oscillator.update(98, 98, 98, 10), (False, expect_exit))
