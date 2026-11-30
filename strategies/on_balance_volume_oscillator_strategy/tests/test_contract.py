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


    def test_manual_signed_volume_and_emas_by_bar(self):
        oscillator = MOD.ObvOscillator(2, 2, 3)
        # 成交量都为 10，正负量之和依次为 +20、0、-20、-20、0、+20。
        close = [100, 101, 102, 101, 100, 99, 100, 101]
        expected = [0, 0, 0, -1, 0, 0, 1, 0]
        values = [None, None, 1, 0, -1, -1, 0, 1]
        for price, direction, value in zip(close, expected, values):
            self.assertEqual(oscillator.update(price, 10), direction)
            self.assertEqual(oscillator.oscillator, value)
        self.assertAlmostEqual(oscillator.fast, 139 / 243)
        self.assertAlmostEqual(oscillator.slow, 11 / 32)
        zero = MOD.ObvOscillator(2, 2, 3)
        self.assertEqual([zero.update(p, 0) for p in close], [0] * len(close))
        self.assertIsNone(zero.fast)

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_fixed_ohlcv_short_then_reduce_only_before_reopening(self, approval, snapshot):
        settings = config(volume_length=2, fast_length=2, slow_length=3)
        strategy, submitted, positions, working, _ = harness(settings)
        close = [100, 101, 102, 101, 100, 99, 100]
        for i, price in enumerate(close):
            opening = close[i - 1] if i else close[0]
            if i == 4:
                # E1 在下一根开盘 101 部分成交，剩余同根成交。
                self.assertEqual(submitted, [("MARKET", OrderSide.SELL, 1.0, False)])
                positions.append(SimpleNamespace(avg_px_open=101, quantity=1.0, side=PositionSide.SHORT))
            strategy.on_bar(bar(settings, i, (opening, max(price, opening) + 1, min(price, opening) - 1, price, 10)))
            self.assertEqual(len(submitted), 0 if i < 3 else 1 if i < 6 else 2)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.BUY, 1.0, True))
        event = SimpleNamespace(instrument_id=settings.instrument_id)
        working.append("X1")
        positions[0].quantity = 0.25
        strategy.on_position_closed(event)
        self.assertEqual(len(submitted), 2)
        positions.clear()
        working.clear()
        # X1 确认归零后，以新的快照提交 E2，旧仓数量不加到开仓单。
        strategy.on_position_closed(event)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.BUY, 1.0, False))
        self.assertEqual(snapshot.call_count, 2)
        self.assertEqual(approval.call_count, 2)

    @patch.object(MOD, "account_exposure_snapshot")
    def test_fixed_quantity_multiplier_and_current_equity_hard_cap(self, snapshot):
        strategy, submitted, _, _, _ = harness(config())
        strategy.instrument.multiplier = 0.01
        for equity, gross, reserved in ((100, 5, 0), (100, 0, 5), (99, 0, 0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved):
                snapshot.return_value = ExposureSnapshot(equity, gross, reserved)
                from contextlib import redirect_stdout
                from io import StringIO
                output = StringIO()
                with redirect_stdout(output):
                    strategy._submit_entry(100, OrderSide.BUY)
                event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
                self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
                self.assertEqual(event["error"]["effect"], "known_no_effect")
                self.assertFalse(event["error"]["retry_safe"])
                self.assertEqual(event["error"]["recovery"], "correct_input")
        self.assertFalse(submitted)
        snapshot.return_value = ExposureSnapshot(101, 0, 0)
        strategy._submit_entry(100, OrderSide.BUY)
        self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 100.0, False)])

    def test_partial_short_stop_cancels_remainder_and_waits_for_terminal(self):
        settings = config(volume_length=2, fast_length=2, slow_length=3)
        strategy, submitted, positions, working, _ = harness(settings)
        positions.append(SimpleNamespace(avg_px_open=100, quantity=0.75, side=PositionSide.SHORT))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(settings, 1, (110, 112, 109, 111, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        strategy.on_bar(bar(settings, 2, (111, 112, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        positions[0].quantity = 1.0
        working.clear()
        strategy.on_bar(bar(settings, 3, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1"), ("MARKET", OrderSide.BUY, 1.0, True)])
