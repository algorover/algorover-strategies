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
            price_increment=0.01, make_price=lambda price: round(price, 2),
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            order=lambda _id: SimpleNamespace(is_reduce_only=True, tags=["source-exit"]),
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            stop_market=lambda **kwargs: ("STOP", kwargs["order_side"], kwargs["quantity"], kwargs["trigger_price"], kwargs["reduce_only"]),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in (
        "on_reset", "on_bar", "_process_bar", "_submit_entry", "_state", "_reconcile", "_cancel",
        "on_order_canceled", "on_order_rejected", "_stop_hit", "on_position_closed",
        "on_position_opened", "on_position_changed",
    ):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy._direction = Strategy._direction
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 86400000000000,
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
        self.assertEqual(alpaca_interval_from_bar_type(settings.bar_type), '1Day')
        venue = preset["backtest"]["venues"]["ALPACA"]
        self.assertEqual(venue["account_type"], 'MARGIN')
        self.assertTrue(venue["use_regular_trading_hours"])
        self.assertEqual(venue["adjustment"], "all")
        self.assertEqual(manifest["execution_profile"]["shorting_required"], True)
        self.assertEqual(instance.config.stop_loss_pct, 10.0)
        self.assertEqual(fields["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertFalse(fields["max_total_exposure_fraction"]["editable"])
        self.assertEqual(set(manifest["translations"]), {"zh-CN", "zh-TW", "ko"})
        self.assertEqual(manifest["required_order_types"], ["MARKET", "STOP_MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["ALPACA"]["taker_fee_bps"], 0,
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

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_rsi_flip_and_real_fill_stop(self, approved, snapshot):
        settings = config(rsi_length=2)
        strategy, submitted, positions, working, _ = harness(settings)
        event = SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S1")
        position = SimpleNamespace(avg_px_open=102, quantity=1, side=PositionSide.LONG)
        for i, price in enumerate((100, 99, 98, 102, 104, 103)):
            strategy.on_bar(bar(settings, i, (price,price,price,price,100)))
            if i < 3:
                self.assertFalse(submitted)
            if i == 3:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 1, False)])
                positions.append(position)
                strategy.on_position_opened(event)
                self.assertEqual(submitted[-1], ("STOP", OrderSide.SELL, 1, 100.8, True))
                working.append(SimpleNamespace(
                    is_reduce_only=True, client_order_id="S1", tags=["source-exit"],
                    trigger_price=100.8, leaves_qty=1,
                ))
        self.assertEqual(submitted[-1], ("CANCEL", "S1"))
        working.clear()
        strategy.on_order_canceled(event)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1, True))
        positions.clear()
        strategy.on_position_closed(event)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1, False))
        positions.append(SimpleNamespace(avg_px_open=103, quantity=1, side=PositionSide.SHORT))
        strategy.on_position_opened(event)
        self.assertEqual(submitted[-1], ("STOP", OrderSide.BUY, 1, 104.2, True))
        self.assertEqual(snapshot.call_count, 2)

    def test_gap_fill_anchors_stop_without_using_stale_previous_close(self):
        strategy, submitted, positions, _, _ = harness(config())
        strategy._last_price = 100
        positions.append(SimpleNamespace(avg_px_open=110, quantity=1, side=PositionSide.LONG))
        strategy.on_position_opened(SimpleNamespace(instrument_id=strategy.config.instrument_id))
        self.assertEqual(submitted, [("STOP", OrderSide.SELL, 1, 108.8, True)])
