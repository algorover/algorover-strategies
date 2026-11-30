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
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 7200000000000,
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
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 10,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))



    prices = [100,100,100,101,102,103,96,96]

    def sample_settings(self):
        return config(ema_length=2,sma_length=3,slow_sma_length=4,macd_fast=2,macd_slow=4)

    def test_delayed_cross_and_signal_anchored_stop(self):
        signal=MOD.TrendCashSignal(self.sample_settings())
        results=[]
        for i,p in enumerate(self.prices):
            results.append(signal.update(p))
            if i==3:
                self.assertAlmostEqual(signal.stop_price,95.95)
        self.assertEqual(results,[(False,False)]*3+[(True,False)]+[(False,False)]*3+[(False,True)])
        signal=MOD.TrendCashSignal(self.sample_settings())
        for p in self.prices[:5]:
            signal.update(p,False)
        self.assertFalse(signal.requested_position)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(1050,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_fixed_cash_and_delayed_cross_close(self,approved,snapshot):
        settings=self.sample_settings()
        strategy,submitted,positions,_,_=harness(settings)
        for i,p in enumerate(self.prices):
            if i==4:
                self.assertEqual(submitted,[("MARKET",OrderSide.BUY,9.9,False)])
                positions.append(SimpleNamespace(avg_px_open=102,quantity=9.9,side=PositionSide.LONG))
            strategy.on_bar(bar(settings,i,(p,p+1,p-1,p,10)))
            self.assertEqual(len(submitted),0 if i<3 else 1 if i<7 else 2)
        self.assertEqual(submitted[-1],("MARKET",OrderSide.SELL,9.9,True))
        self.assertEqual(approved.call_args.kwargs["context"]["target_notional"],1000)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(900,0,0))
    @patch.object(MOD,"emit_order_sizing_rejection")
    def test_rejected_cash_entry_keeps_source_intent_until_signal_exit(self,rejected,snapshot):
        settings=self.sample_settings()
        strategy,submitted,_,_,_=harness(settings)
        for i,p in enumerate(self.prices[:7]):
            strategy.on_bar(bar(settings,i,(p,p+1,p-1,p,10)))
        self.assertTrue(strategy._signal.requested_position)
        self.assertEqual(rejected.call_count,1)
        self.assertEqual(submitted,[])
        strategy.on_bar(bar(settings,7,(96,97,95,96,10)))
        self.assertFalse(strategy._signal.requested_position)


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
        strategy, submitted, _, _, _ = harness(config(entry_cash=50))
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
