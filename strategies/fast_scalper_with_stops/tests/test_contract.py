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
            make_price=lambda raw: round(raw,2),
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            order=lambda _: None,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: ("STOP_MARKET",kw["order_side"],kw["quantity"],kw["trigger_price"],kw["reduce_only"]),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_clear_exit", "_stop_hit", "on_position_closed", "_protected_reference", "_sync_source_stop"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy._is_source_stop = Strategy._is_source_stop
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
        self.assertEqual(manifest["required_order_types"], ["MARKET","STOP_MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))



    def test_ema_equality_and_cross(self):
        signal=MOD.FastEmaCross(config(fast_length=1,slow_length=3))
        self.assertEqual([signal.update(p)[0] for p in (100,102,101.5,99)],[0,1,0,-1])

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(1000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_resting_signal_stop_and_reverse_after_cancel_race(self, approved, snapshot):
        settings=config(fast_length=1,slow_length=3)
        strategy,submitted,positions,working,_=harness(settings)
        strategy.on_bar(bar(settings,0,(100,100,100,100,10)))
        strategy.on_bar(bar(settings,1,(102,102,102,102,10)))
        self.assertEqual(submitted,[("MARKET",OrderSide.BUY,9.8,False)])
        positions.append(SimpleNamespace(avg_px_open=101.5,quantity=9.8,side=PositionSide.LONG))
        strategy.on_bar(bar(settings,2,(101.5,101.5,101.5,101.5,10)))
        self.assertEqual(submitted[-1],("STOP_MARKET",OrderSide.SELL,9.8,100.98,True))
        working.append(SimpleNamespace(is_reduce_only=True,tags=["source-stop"],client_order_id="S1"))
        strategy.on_bar(bar(settings,3,(99,99,99,99,10)))
        self.assertEqual(submitted[-1],("CANCEL","S1"))
        positions[0].quantity=4
        working.clear()
        strategy.on_bar(bar(settings,4,(99,99,99,99,10)))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,4,True))
        positions.clear()
        strategy.on_position_closed(SimpleNamespace(instrument_id=settings.instrument_id))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,10.1,False))
        self.assertAlmostEqual(strategy._entry_stop,99.99)


    def test_cancel_racing_partial_entry_before_reduce_only_stop(self):
        strategy, submitted, positions, working, _ = harness(config())
        strategy._entry_stop = 101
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
                strategy._submit_entry(100, OrderSide.BUY)
            event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
        self.assertFalse(submitted)

    def test_rebuild_source_stop_from_opening_order_tag(self):
        settings=config(fast_length=1,slow_length=3)
        strategy,submitted,positions,_,_=harness(settings)
        strategy.cache.order=lambda _: SimpleNamespace(tags=["source-reference:98.5"])
        positions.append(SimpleNamespace(avg_px_open=100,quantity=.5,side=PositionSide.LONG,opening_order_id="E1"))
        strategy.on_bar(bar(settings,0,(101,101,101,101,10)))
        self.assertEqual(submitted,[("STOP_MARKET",OrderSide.SELL,.5,98.5,True)])
