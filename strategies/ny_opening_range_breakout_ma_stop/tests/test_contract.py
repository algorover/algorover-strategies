import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from algorover_backtest_core.order_sizing import ExposureSnapshot
from nautilus_trader.model.enums import OrderSide, PositionSide, OrderType
from nautilus_trader.common.component import TestClock
from nautilus_trader.common.factories import OrderFactory
from nautilus_trader.model.identifiers import TraderId,StrategyId
from nautilus_trader.model.objects import Price,Quantity
from nautilus_trader.adapters.alpaca.orders import bracket_legs,attach_bracket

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
            make_qty=lambda raw, *, round_down: Quantity.from_int(int(raw)),
            make_price=lambda raw: Price(raw, 2),
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=OrderFactory(TraderId("UNIT-001"),StrategyId("unit-001"),TestClock()),
        submit_order_list=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 60000000000,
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
        from nautilus_trader.adapters.alpaca.data import alpaca_interval_from_bar_type
        self.assertEqual(str(settings.instrument_id), 'SPY:ARCA.ALPACA')
        self.assertEqual(alpaca_interval_from_bar_type(settings.bar_type), '1Min')
        venue = preset["backtest"]["venues"]["ALPACA"]
        self.assertEqual(venue["account_type"], 'CASH')
        self.assertTrue(venue["use_regular_trading_hours"])
        self.assertEqual(venue["adjustment"], "all")
        self.assertEqual(manifest["execution_profile"]["shorting_required"], False)
        self.assertEqual(instance.config.stop_loss_pct, 10.0)
        self.assertEqual(fields["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertFalse(fields["max_total_exposure_fraction"]["editable"])
        self.assertEqual(set(manifest["translations"]), {"zh-CN", "zh-TW", "ko"})
        self.assertEqual(manifest["required_order_types"], ["MARKET","LIMIT","STOP_MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["ALPACA"]["taker_fee_bps"], 0,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))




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
                strategy._submit_entry(100,99)
            event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
        self.assertFalse(submitted)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(1000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_complete_range_then_prior_breakout_yields_native_bracket(self,approved,snapshot):
        from datetime import datetime
        settings=config()
        for timestamp in ("2026-03-02T14:30:00+00:00","2026-03-16T13:30:00+00:00"):
            with self.subTest(timestamp=timestamp):
                strategy,submitted,_,_,_=harness(settings)
                start=int(datetime.fromisoformat(timestamp).timestamp())*10**9
                for i in range(18):
                    price=100 if i<15 else 104 if i==15 else 105
                    root=bar(settings,i,(price,price+1,price-1,price,100))
                    root.ts_event=start+i*60*10**9
                    strategy.on_bar(root)
                    if i<16:
                        self.assertFalse(submitted)
                self.assertEqual(len(submitted),1)
                entry,tp,stop=bracket_legs(submitted[0].orders)
                self.assertEqual((entry.order_type,tp.order_type,stop.order_type),(OrderType.MARKET,OrderType.LIMIT,OrderType.STOP_MARKET))
                self.assertEqual(float(entry.quantity),1)
                self.assertTrue(tp.is_reduce_only and stop.is_reduce_only)
                request={}
                attach_bracket(request,tp,stop)
                self.assertEqual(request,{"order_class":"bracket","take_profit":{"limit_price":"120.00"},"stop_loss":{"stop_price":"99.00"}})
        self.assertEqual(snapshot.call_count,2)

    def test_missing_root_prevents_bracket_signal(self):
        from datetime import datetime
        strategy,submitted,_,_,_=harness(config())
        start=int(datetime.fromisoformat("2026-03-02T14:30:00+00:00").timestamp())*10**9
        for i in range(18):
            if i==5:
                continue
            close=100 if i<15 else 104
            root=bar(strategy.config,i,(close,close+1,close-1,close,100))
            root.ts_event=start+i*60*10**9
            strategy.on_bar(root)
        self.assertFalse(submitted)

    def test_risk_exit_cancels_entry_and_children_before_using_remaining_shares(self):
        strategy,submitted,positions,working,_=harness(config())
        positions.append(SimpleNamespace(avg_px_open=100,quantity=1,side=PositionSide.LONG))
        working.extend(SimpleNamespace(is_reduce_only=side,client_order_id=id_) for side,id_ in (
            (False,"E1"),(True,"TP"),(True,"SL"),
        ))
        strategy.on_bar(bar(strategy.config,0,(89,89,89,89,100)))
        self.assertEqual(submitted,[("CANCEL","E1"),("CANCEL","TP"),("CANCEL","SL")])
        working.pop(0)
        strategy.on_bar(bar(strategy.config,1,(99,99,99,99,100)))
        self.assertEqual(len(submitted),3)
        positions[0].quantity=2
        working.clear()
        strategy.on_bar(bar(strategy.config,2,(99,99,99,99,100)))
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,2,True))
