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
            make_price=float,
            multiplier=1.0, min_quantity=0.01, min_notional=5.0,
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
            order=lambda order_id: SimpleNamespace(is_reduce_only=True,tags=["take-profit"] if order_id=="T1" else []),
        ),
        order_factory=SimpleNamespace(
            limit=lambda **kwargs: ("LIMIT",kwargs["order_side"],kwargs["quantity"],kwargs["price"],kwargs["reduce_only"]),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        modify_order=lambda order, *, price: submitted.append(("MODIFY",order.client_order_id,price)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_execution_state", "_sync_target", "_advance_exit", "on_position_closed", "on_order_canceled"):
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
        self.assertEqual(instance.config.stop_loss_pct, 20.0)
        self.assertEqual(fields["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertFalse(fields["max_total_exposure_fraction"]["editable"])
        self.assertEqual(set(manifest["translations"]), {"zh-CN", "zh-TW", "ko"})
        self.assertEqual(manifest["required_order_types"], ["MARKET","LIMIT"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))



    prices=[90,90,100,101,102,110,111,108,112,79]

    def sample_settings(self):
        return config(sma_length=3,trend_lag=1)

    def test_sma_modes_and_trend_exit_threshold(self):
        rising=MOD.CyclePositionSignal(self.sample_settings())
        self.assertEqual([rising.update(p)[0] for p in self.prices[:4]],[0,0,0,1])
        self.assertEqual(rising.average,97)
        falling=MOD.CyclePositionSignal(config(mode="Buy Downtrend",sma_length=3,trend_lag=1))
        self.assertEqual([falling.update(p) for p in (100,100,90,114)],[(0,False),(0,False),(1,False),(0,True)])

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(105000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_limit_persists_reprices_and_cancels_before_protective_market(self,approved,snapshot):
        settings=self.sample_settings()
        strategy,submitted,positions,working,_=harness(settings)
        for i,p in enumerate(self.prices):
            if i==4:
                self.assertEqual(submitted,[("MARKET",OrderSide.BUY,990.09,False)])
                positions.append(SimpleNamespace(id="P1",avg_px_open=100,quantity=990.09,side=PositionSide.LONG))
            if i==7:
                self.assertEqual(submitted[-1],("LIMIT",OrderSide.SELL,990.09,111,True))
                working.append(SimpleNamespace(is_reduce_only=True,client_order_id="T1",price=111,tags=["take-profit"]))
            strategy.on_bar(bar(settings,i,(p,p+1,p-1,p,10)))
            if i==7:
                self.assertEqual(len(submitted),2)
            if i==8:
                self.assertEqual(submitted[-1],("MODIFY","T1",112))
        self.assertEqual(submitted[-1],("CANCEL","T1"))
        positions[0].quantity=400
        working.clear()
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id,client_order_id="T1"))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,400,True))

    def test_source_loss_threshold_uses_limit_before_independent_safety_level(self):
        settings=self.sample_settings()
        strategy,submitted,positions,_,_=harness(settings)
        positions.append(SimpleNamespace(id="P1",avg_px_open=100,quantity=1,side=PositionSide.LONG))
        strategy.on_bar(bar(settings,0,(88,89,87,88,10)))
        self.assertEqual(submitted,[("LIMIT",OrderSide.SELL,1,88,True)])


    def test_cancel_racing_partial_entry_before_reduce_only_stop(self):
        strategy, submitted, positions, working, _ = harness(config())
        positions.append(SimpleNamespace(avg_px_open=100, quantity=0.75, side=PositionSide.LONG))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(strategy.config, 1, (80, 81, 78, 79, 10)))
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
        strategy, submitted, _, _, _ = harness(config(entry_cash=50))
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

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(105000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_normal_limit_fill_rearms_persistent_entry_signal(self,approved,snapshot):
        settings=self.sample_settings()
        strategy,submitted,_,_,_=harness(settings)
        for i,p in enumerate(self.prices[:4]):
            strategy.on_bar(bar(settings,i,(p,p+1,p-1,p,10)))
        self.assertEqual(len(submitted),1)
        strategy.on_position_closed(SimpleNamespace(instrument_id=settings.instrument_id))
        strategy.on_bar(bar(settings,4,(101.5,102.5,100.5,101.5,10)))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.BUY,985.22,False))
        self.assertEqual(approved.call_count,2)
