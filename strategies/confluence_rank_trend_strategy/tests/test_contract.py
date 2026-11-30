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
            make_price=lambda raw: round(raw,2),
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
            order=lambda _id: SimpleNamespace(is_reduce_only=True),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
            stop_market=lambda **kw: ("STOP_MARKET", kw["order_side"], kw["quantity"], kw["trigger_price"], kw["reduce_only"]),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_execution_state", "_request_cancel", "_reconcile_protection", "on_position_opened", "on_position_changed", "on_position_closed", "on_order_canceled", "on_order_rejected"):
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
        self.assertEqual(manifest["required_order_types"], ["MARKET", "STOP_MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))




    def test_cancel_racing_partial_entry_before_reduce_only_stop(self):
        strategy, submitted, positions, working, _ = harness(config(exit_score=0.0))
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
        for gross, reserved in ((99, 0), (0, 99)):
            snapshot.return_value = ExposureSnapshot(100, gross, reserved)
            from contextlib import redirect_stdout
            from io import StringIO
            output = StringIO()
            with redirect_stdout(output):
                strategy._submit_entry(100, OrderSide.BUY, .5, 100)
            event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
        self.assertFalse(submitted)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(1000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_rank_risk_and_native_stop_follow_actual_fill(self, approved, snapshot):
        settings = config(fast_length=2,slow_length=5,rsi_length=2,atr_length=2,rank_length=50,
                          efficiency_length=5,volume_length=5,entry_score=70.)
        strategy,submitted,positions,working,_=harness(settings)
        signal=MOD.ConfluenceRank(settings)
        fixtures = [(100,100,10)]*52+[(101,100,100),(102,101,100),(103,102,100),
                                     (104,103,100),(101,102,100)]
        for i,(p,o,v) in enumerate(fixtures):
            distance,score,_,buy,_=signal.update(p,o,p+1,p-1,v)
            self.assertEqual(buy,i==52)
            if i==52:
                self.assertEqual((distance,score),(6,80))
            strategy.on_bar(bar(settings,i,(o,p+1,p-1,p,v)))
            if i==52:
                self.assertEqual(submitted,[("MARKET",OrderSide.BUY,1.11,False)])
                positions.append(SimpleNamespace(avg_px_open=101,quantity=.40,side=PositionSide.LONG))
                working.append(SimpleNamespace(client_order_id="E1",is_reduce_only=False))
                strategy.on_position_opened(SimpleNamespace(instrument_id=settings.instrument_id,last_px=101))
                self.assertEqual(submitted[-1],("STOP_MARKET",OrderSide.SELL,.40,95,True))
                working.append(SimpleNamespace(client_order_id="X1",is_reduce_only=True,tags=["source-exit"],
                                               trigger_price=95,leaves_qty=.40))
            if i==53:
                self.assertEqual(submitted[-1],("CANCEL","X1"))
                positions[0].quantity=.60
                working.pop()
                strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id,client_order_id="X1"))
                self.assertEqual(submitted[-1],("STOP_MARKET",OrderSide.SELL,.60,96,True))
                working.append(SimpleNamespace(client_order_id="X2",is_reduce_only=True,tags=["source-exit"],
                                               trigger_price=96,leaves_qty=.60))
        self.assertIn(("CANCEL","X2"),submitted)
        self.assertEqual(submitted[-1],("CANCEL","E1"))
        self.assertEqual(snapshot.call_count,1)
        positions[0].quantity=.75
        working.clear()
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id,client_order_id="E1"))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,.75,True))
        strategy.on_order_rejected(SimpleNamespace(instrument_id=settings.instrument_id,client_order_id="M1"))
        positions[0].quantity=.5
        strategy.on_bar(bar(settings,57,(100,101,98,99,100)))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,.5,True))

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(1000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_short_open_uses_mirrored_native_stop(self, approved, snapshot):
        settings = config(fast_length=2,slow_length=5,rsi_length=2,atr_length=2,rank_length=50,
                          efficiency_length=5,volume_length=5,entry_score=70.)
        strategy,submitted,positions,_,_=harness(settings)
        for i in range(52):
            strategy.on_bar(bar(settings,i,(100,101,99,100,10)))
        self.assertEqual(submitted,[])
        strategy.on_bar(bar(settings,52,(100,100,98,99,100)))
        self.assertEqual(submitted,[("MARKET",OrderSide.SELL,1.11,False)])
        positions.append(SimpleNamespace(avg_px_open=99,quantity=.5,side=PositionSide.SHORT))
        strategy.on_position_opened(SimpleNamespace(instrument_id=settings.instrument_id,last_px=99))
        self.assertEqual(submitted[-1],("STOP_MARKET",OrderSide.BUY,.5,105,True))
