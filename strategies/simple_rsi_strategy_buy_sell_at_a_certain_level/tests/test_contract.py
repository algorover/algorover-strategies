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
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_clear_exit", "_stop_hit", "on_position_closed"):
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
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 7.5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))



    def test_wilder_seed_and_strict_thresholds(self):
        signal=MOD.CashRsiTrendSignal(config(rsi_length=2))
        self.assertEqual([signal.update(p) for p in (100,99,98,104,105,99)],[0,0,-1,1,1,-1])
        self.assertAlmostEqual(signal.rsi.rsi,100 * 1 / (1 + 3.125))
        signal=MOD.CashRsiTrendSignal(config(rsi_length=2,lower_rsi=25,upper_rsi=75))
        self.assertEqual([signal.update(p) for p in (100,97,98)],[0,0,0])
        self.assertEqual(signal.rsi.rsi,25)

    @patch.object(MOD,"account_exposure_snapshot",return_value=ExposureSnapshot(2000,0,0))
    @patch.object(MOD,"emit_order_sizing_approved")
    def test_fixed_cash_short_and_confirmed_reversal(self,approved,snapshot):
        settings=config(rsi_length=2)
        strategy,submitted,positions,working,_=harness(settings)
        close=[100,99,98,104]
        for i,price in enumerate(close):
            if i==3:
                self.assertEqual(submitted,[("MARKET",OrderSide.SELL,10.2,False)])
                positions.append(SimpleNamespace(avg_px_open=98,quantity=10.2,side=PositionSide.SHORT))
            opening=close[i-1] if i else price
            strategy.on_bar(bar(settings,i,(opening,max(opening,price)+1,min(opening,price)-1,price,10)))
            self.assertEqual(len(submitted),0 if i<2 else 1 if i<3 else 2)
        self.assertEqual(submitted[-1],("MARKET",OrderSide.BUY,10.2,True))
        event=SimpleNamespace(instrument_id=settings.instrument_id)
        working.append("X1")
        strategy.on_position_closed(event)
        self.assertEqual(len(submitted),2)
        positions.clear()
        working.clear()
        strategy.on_position_closed(event)
        self.assertEqual(submitted[-1],("MARKET",OrderSide.BUY,9.61,False))
        self.assertEqual(snapshot.call_count,2)
        self.assertEqual([x.kwargs["context"]["target_notional"] for x in approved.call_args_list],[1000,1000])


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
