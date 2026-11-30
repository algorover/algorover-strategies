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
            make_price=lambda value: round(value, 2),
            multiplier=1.0, min_quantity=0.01, min_notional=5.0,
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
            order=lambda order_id: next((order for order in working if order.client_order_id == order_id), None),
        ),
        order_factory=SimpleNamespace(
            limit=lambda **kwargs: ("LIMIT", kwargs["order_side"], kwargs["quantity"], kwargs["price"], kwargs["reduce_only"]),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        modify_order=lambda order, *, price: submitted.append(("MODIFY", order.client_order_id, price)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_execution_state", "_sync_target", "_advance_exit", "on_position_closed", "on_order_canceled", "on_order_rejected",
                 "on_order_modify_rejected"):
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
        self.assertEqual(manifest["required_order_types"], ["MARKET","LIMIT"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))



    candles = [
        (100,102,99,101,1),(101,103,95,98,1),(102,104,96,99,1),
        (98,108,97,106,1),(105,107,103,105,1),(105,109,104,106,1),
    ]

    def sample_settings(self):
        return config(pivot_left=1,pivot_right=1,ema_length=2)

    def test_delayed_pivot_consumed_zone_and_mirror(self):
        for sign in (1,-1):
            signal=MOD.StructureRetestSignal(self.sample_settings())
            result=[]
            for i,(opening,high,low,close,_) in enumerate(self.candles):
                prices=(opening,high,low,close) if sign>0 else (200-opening,200-low,200-high,200-close)
                result.append(signal.update(*prices))
                if i==1:
                    self.assertEqual(signal.last_low if sign>0 else signal.last_high,0)
                if i==2:
                    self.assertEqual(signal.last_low if sign>0 else signal.last_high,1)
                if i==3:
                    self.assertEqual(signal.bull_zone if sign>0 else signal.bear_zone,(98,106) if sign>0 else (94,102))
            self.assertEqual(result,[0,0,0,0,sign,0])
            self.assertIsNone(signal.bull_zone if sign>0 else signal.bear_zone)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(100000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_one_entry_limit_from_actual_fill_and_stop_cancel_race(self,approved,snapshot):
        settings=self.sample_settings()
        strategy,submitted,positions,working,_=harness(settings)
        for i,candle in enumerate(self.candles):
            if i==5:
                self.assertEqual(submitted,[("MARKET",OrderSide.BUY,4.76,False)])
                positions.append(SimpleNamespace(id="P1",avg_px_open=105,quantity=4.76,side=PositionSide.LONG))
            strategy.on_bar(bar(settings,i,candle))
        self.assertEqual(submitted[-1],("LIMIT",OrderSide.SELL,4.76,107.1,True))
        target=SimpleNamespace(is_reduce_only=True,client_order_id="T1",price=107.1,tags=["take-profit"])
        working.append(target)
        with patch.object(strategy._signal,"update",return_value=1):
            strategy.on_bar(bar(settings,6,(106,107,100,103,1)))
        self.assertEqual(len(submitted),2)
        strategy.on_bar(bar(settings,7,(103,104,92,93,1)))
        self.assertEqual(submitted[-1],("CANCEL","T1"))
        positions[0].quantity=3.2
        working.clear()
        strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,3.2,True))
        self.assertEqual(approved.call_count,1)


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
        strategy, submitted, _, _, _ = harness(config(order_fraction=.05))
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

    def test_rejected_limit_amendment_does_not_disable_protective_exit(self):
        settings = self.sample_settings()
        strategy, submitted, positions, working, _ = harness(settings)
        positions.append(SimpleNamespace(id="P1", avg_px_open=105, quantity=4.76, side=PositionSide.LONG))
        working.append(SimpleNamespace(is_reduce_only=True, client_order_id="T1", price=106, tags=["take-profit"]))
        strategy.on_bar(bar(settings, 0, (105, 106, 104, 105, 1)))
        self.assertEqual(submitted, [("MODIFY", "T1", 107.1)])
        event = SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="T1")
        strategy.on_order_modify_rejected(event)
        strategy.on_bar(bar(settings, 1, (105, 106, 104, 105, 1)))
        self.assertEqual(submitted, [("MODIFY", "T1", 107.1)])
        strategy.on_bar(bar(settings, 2, (105, 106, 92, 93, 1)))
        self.assertEqual(submitted[-1], ("CANCEL", "T1"))
        working.clear()
        strategy.on_order_canceled(event)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 4.76, True))
