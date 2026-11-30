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
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))



    def test_all_averages_and_hull_integer_half(self):
        for kind, expected in [("SMA",107),("EMA",968/9),("SMMA",106),("WMA",108),("VWMA",105.5),("DEMA",2956/27)]:
            average = MOD.ExtendedAverage(kind, 2)
            for price, volume in [(100,1),(104,3),(110,1)]:
                result = average.update(price, volume)
            self.assertAlmostEqual(result, expected, msg=kind)
        hull = MOD.ExtendedAverage("HMA",3)
        self.assertEqual([hull.update(p,1) for p in (100,104,110)], [None,None,None])
        self.assertAlmostEqual(hull.update(112,1), 1025/9)
        with self.assertRaises(ValueError):
            Strategy(config(average_kind="HMA",short_length=1))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_stop_uses_next_open_and_reverse_waits_for_flat(self, approved, snapshot):
        settings = config(short_length=1, medium_length=2, long_length=3, source_stop_pct=2)
        strategy, submitted, positions, working, _ = harness(settings)
        close = [100,100,100,103,95]
        outputs = [(0,False,False),(0,False,False),(0,False,False),(1,False,False),(-1,True,False)]
        oracle = MOD.TrendFilteredCrossSignal(settings)
        for i, price in enumerate(close):
            if i == 4:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 0.48, False)])
                positions.append(SimpleNamespace(avg_px_open=100, quantity=0.48, side=PositionSide.LONG))
            opening = 102 if i == 4 else price
            self.assertEqual(oracle.update(opening,104,94,price,10), outputs[i])
            strategy.on_bar(bar(settings, i, (opening,104,94,price,10)))
            self.assertEqual(len(submitted), max(0, i-2))
        self.assertEqual(oracle.trade_price, 102)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.48, True))
        event = SimpleNamespace(instrument_id=settings.instrument_id)
        working.append("X1")
        strategy.on_position_closed(event)
        self.assertEqual(len(submitted),2)
        working.clear()
        positions.clear()
        strategy.on_position_closed(event)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.52, False))

    def test_optional_source_exit_can_fire_without_opposite_entry(self):
        settings = config(short_length=1, medium_length=2, long_length=3, source_profit_pct=1)
        signal = MOD.TrendFilteredCrossSignal(settings)
        for price in (100,100,100,103):
            signal.update(price,104,100,price,10)
        self.assertEqual(signal.update(100,104,100,102,10), (0,True,False))
        self.assertEqual(signal.trade_price, 100)
        self.assertEqual(signal.active_direction, 0)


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
