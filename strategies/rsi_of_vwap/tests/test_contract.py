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
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], kwargs.get("reduce_only", False)),
        ),
        submit_order=lambda order, **_: submitted.append(order),
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_price_exit", "_reduce_third"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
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



    def test_vwap_reset_uses_open_time_and_rsi_uses_prior_session(self):
        settings = config(rsi_length=1, ema_length=2)
        signal = MOD.SessionVwapRsiSignal(settings)
        day = signal.DAY_NS
        self.assertEqual(signal.update(day-2, 99, 99, 99, 3), (False,False,False))
        self.assertEqual(signal.update(day-1, 103, 103, 103, 1), (False,False,False))
        self.assertEqual(signal.vwap, 100)
        self.assertEqual(signal.update(day, 98, 98, 98, 1), (False,True,False))
        self.assertEqual(signal.vwap, 98)
        self.assertEqual(signal.rsi.rsi, 0)

    def test_both_binance_close_stamps_assign_the_same_session(self):
        settings = config()
        midnight = MOD.SessionVwapRsiSignal.DAY_NS
        for offset in (-1_000_000, 0):
            strategy, _, _, _, _ = harness(settings)
            closing = bar(settings, 0, (100,100,100,100,10))
            closing.ts_event = midnight + offset
            strategy.on_bar(closing)
            self.assertEqual(strategy._signal.session, 0)
            opening = bar(settings, 1, (101,101,101,101,10))
            opening.ts_event = midnight + 3_600_000_000_000 + offset
            strategy.on_bar(opening)
            self.assertEqual(strategy._signal.session, 1)
            self.assertEqual(strategy._signal.vwap, 101)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(1000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_entry_partial_and_following_full_exit(self, approved, snapshot):
        settings = config(rsi_length=1, ema_length=2, exit_rsi=0, risk_budget_pct=2.5)
        strategy, submitted, positions, working, _ = harness(settings)
        # 等量典型价序列对应 VWAP 100,99,101,100,102；首个 RSI 上穿时仍空仓。
        for i, price in enumerate((100,98,105,97,110)):
            if i == 3:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 4.76, False)])
                positions.append(SimpleNamespace(id="P1", avg_px_open=100, quantity=4.76, side=PositionSide.LONG))
            strategy.on_bar(bar(settings,i,(price,price,price,price,10)))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1.58, True))
        self.assertEqual(len(submitted),2)
        # 部分市价单遇到全平，先撤未终结余单，再以竞态后的真实剩余量退出。
        working.append(SimpleNamespace(is_reduce_only=True, client_order_id="X1", tags=["partial-exit"]))
        strategy.on_bar(bar(settings,5,(94,94,94,94,10)))
        self.assertEqual(submitted[-1], ("CANCEL","X1"))
        positions[0].quantity = 3.18
        working.clear()
        strategy.on_bar(bar(settings,6,(100,100,100,100,10)))
        self.assertEqual(submitted[-1], ("MARKET",OrderSide.SELL,3.18,True))
        self.assertEqual(snapshot.call_count,1)
        self.assertEqual(approved.call_args.kwargs["context"]["target_notional"],500)

    def test_source_stop_unit_and_coincident_reduce_prefers_flatten(self):
        settings = config()
        strategy, submitted, positions, _, _ = harness(settings)
        strategy.instrument.multiplier = 0.1
        position = SimpleNamespace(id="P1",avg_px_open=100,quantity=9.99,side=PositionSide.LONG)
        self.assertFalse(strategy._price_exit(position,94))
        position.quantity = 10
        self.assertFalse(strategy._price_exit(position,95))
        self.assertTrue(strategy._price_exit(position,94))
        positions.append(position)
        with patch.object(strategy._signal,"update",return_value=(False,False,True)):
            strategy.on_bar(bar(settings,0,(94,94,94,94,10)))
        self.assertEqual(submitted,[("MARKET",OrderSide.SELL,10,True)])


    def test_cancel_racing_partial_entry_before_reduce_only_stop(self):
        strategy, submitted, positions, working, _ = harness(config())
        positions.append(SimpleNamespace(avg_px_open=100, quantity=0.75, side=PositionSide.LONG))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(strategy.config, 1, (90, 91, 88, 89, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        strategy.on_bar(bar(strategy.config, 2, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        # E1 取消竞争期间额外成交，终结后以剩余真实仓位退出。
        positions[0].quantity = 1.0
        working.clear()
        strategy.on_bar(bar(strategy.config, 3, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1"), ("MARKET", OrderSide.SELL, 1.0, True)])

    @patch.object(MOD, "account_exposure_snapshot")
    def test_hard_cap_counts_equity_position_and_reserved(self, snapshot):
        strategy, submitted, _, _, _ = harness(config())
        for gross, reserved in ((99, 0), (0, 99)):
            snapshot.return_value = ExposureSnapshot(100, gross, reserved)
            from contextlib import redirect_stdout
            from io import StringIO
            output = StringIO()
            with redirect_stdout(output):
                strategy._submit_entry(100)
            event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
        self.assertFalse(submitted)
