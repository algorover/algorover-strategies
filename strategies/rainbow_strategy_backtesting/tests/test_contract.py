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


class ContractTest(unittest.TestCase):
    def test_default_discovery_and_declarations(self):
        settings = config()
        instance = Strategy(settings)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        preset = json.loads((PACKAGE / "configs/default.json").read_text())
        fields = {entry["name"]: entry for entry in manifest["parameter_definitions"]}
        self.assertEqual(set(fields), set(preset["strategy"]))
        self.assertEqual(instance.config.stop_loss_pct, 10.0)
        self.assertEqual(fields["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertFalse(fields["max_total_exposure_fraction"]["editable"])
        self.assertEqual(set(manifest["translations"]), {"zh-CN", "zh-TW", "ko"})
        self.assertEqual(manifest["required_order_types"], ["MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))




    def test_cancel_racing_partial_entry_before_reduce_only_stop(self):
        strategy, submitted, positions, working, _ = harness(config())
        positions.append(SimpleNamespace(avg_px_open=100, quantity=0.75, side=PositionSide.SHORT))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(strategy.config, 1, (110, 112, 109, 111, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        strategy.on_bar(bar(strategy.config, 2, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        # E1 取消竞争期间额外成交，终结后以剩余真实仓位退出。
        positions[0].quantity = 1.0
        working.clear()
        strategy.on_bar(bar(strategy.config, 3, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1"), ("MARKET", OrderSide.BUY, 1.0, True)])

    @patch.object(MOD, "account_exposure_snapshot")
    def test_hard_cap_counts_equity_position_and_reserved(self, snapshot):
        strategy, submitted, _, _, _ = harness(config())
        for gross, reserved in ((1, 0), (0, 1)):
            snapshot.return_value = ExposureSnapshot(100, gross, reserved)
            from contextlib import redirect_stdout
            from io import StringIO
            output = StringIO()
            with redirect_stdout(output):
                strategy._submit_entry(100, OrderSide.BUY)
            event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
        self.assertFalse(submitted)


    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_reference_ribbon_state_filters_and_real_market_orders(self, approved, snapshot):
        from math import sin

        # 预先计算的事件位置对应平均长度 12，显式保留这组对照参数。
        settings = config(average_length=12)
        strategy, submitted, positions, _, _ = harness(settings)
        oscillator = MOD.RainbowState(settings)
        events = {
            23:(0,True), 30:(0,True), 32:(0,True), 41:(0,True), 44:(1,False),
            48:(0,True), 50:(0,True), 59:(0,True), 61:(0,True), 69:(0,True),
            72:(-1,False), 76:(0,True), 78:(0,True),
        }
        for i in range(80):
            close = 100 + 3*sin(i/3) + 2*sin(i/11)
            self.assertEqual(oscillator.update(close+1, close-1, close), events.get(i, (0,False)), i)
            strategy.on_bar(bar(settings, i, (close, close+1, close-1, close, 1)))
            if i == 44:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 1, False)])
                positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=close, quantity=1))
            if i == 48:
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1, True))
                positions.clear()
                strategy.on_position_closed(SimpleNamespace(instrument_id=settings.instrument_id))
            if i == 72:
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1, False))
                positions.append(SimpleNamespace(side=PositionSide.SHORT, avg_px_open=close, quantity=1))
            if i == 76:
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.BUY, 1, True))
        self.assertEqual(snapshot.call_count, 2)

    def test_virtual_anchor_resets_after_atr_gain_or_percent_loss(self):
        def state(anchor, direction, **changes):
            oscillator = MOD.RainbowState(config(rsi_filter=False, **changes))
            oscillator._direction = direction
            oscillator._anchor_side = direction
            oscillator._anchor_price = anchor
            oscillator._trend = lambda _: direction
            return oscillator
        profit = state(100, 1, take_atr_length=1, take_atr_multiple=1.0)
        self.assertEqual(profit.update(107, 105, 106), (0, True))
        self.assertEqual(profit._anchor_side, 0)
        self.assertEqual(profit.update(108, 106, 107), (0, False))
        loss = state(100, -1, atr_take_profit=False, atr_stop=False)
        self.assertEqual(loss.update(104, 102, 103), (0, True))
        self.assertEqual(loss._anchor_price, 0.0)
