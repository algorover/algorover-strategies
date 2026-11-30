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
            order=lambda _id: SimpleNamespace(is_reduce_only=True),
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
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "on_order_rejected", "on_order_cancel_rejected", "_clear_exit", "_stop_hit", "on_position_closed"):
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
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 1,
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

    def test_bar_by_bar_sar_initialization_and_direction_thresholds(self):
        prices = (100, 99, 98, 100, 101, 101, 100, 99, 98, 97, 96, 95, 100)
        values = (None, None, None, None, -1, .64, 2.2472, 3.822256, 5.36581088,
                  14.7931034483, 14.5812413793, 14.0212328309, -.2141453831)
        signal = MOD.ParabolicRsiSignal(config(rsi_length=2))
        for index, (price, expected) in enumerate(zip(prices, values, strict=True)):
            self.assertEqual(signal.update(price)[0], {3: 1, 9: -1, 12: 1}.get(index, 0))
            if expected is None:
                self.assertIsNone(signal.sar)
            else:
                self.assertAlmostEqual(signal.sar, expected)
        only_short = MOD.ParabolicRsiSignal(config(rsi_length=2, trade_direction="short_only"))
        self.assertEqual([only_short.update(p) for p in prices][3], (0, False, True))
        filtered = MOD.ParabolicRsiSignal(config(rsi_length=2, use_rsi_filter=True, long_rsi_minimum=70.0))
        self.assertEqual([filtered.update(p) for p in prices][3], (0, False, False))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_market_flip_waits_for_actual_position_close(self, approved, snapshot):
        settings = config(rsi_length=2)
        strategy, submitted, positions, _, _ = harness(settings)
        for i, price in enumerate((100, 99, 98, 100, 101, 101, 100, 99, 98, 97)):
            if i == 4:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 2, False)])
                positions.append(SimpleNamespace(avg_px_open=100, quantity=2, side=PositionSide.LONG))
            strategy.on_bar(bar(settings, i, (price, price, price, price, 10)))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 2, True))
        closed = SimpleNamespace(instrument_id=settings.instrument_id)
        strategy.on_position_closed(closed)
        self.assertEqual(len(submitted), 2)
        positions.clear()
        strategy.on_position_closed(closed)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 2.06, False))
        self.assertEqual(snapshot.call_count, 2)

    def test_terminal_reduce_only_rejection_reopens_exit_gate(self):
        strategy, submitted, positions, _, _ = harness(config())
        positions.append(SimpleNamespace(avg_px_open=100, quantity=0.75, side=PositionSide.LONG))
        strategy.on_bar(bar(strategy.config, 1, (89, 89, 89, 89, 10)))
        self.assertEqual(submitted, [("MARKET", OrderSide.SELL, 0.75, True)])
        strategy.on_order_rejected(SimpleNamespace(instrument_id=strategy.config.instrument_id, client_order_id="X1"))
        positions[0].quantity = 0.50
        strategy.on_bar(bar(strategy.config, 2, (99, 99, 99, 99, 10)))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.50, True))
