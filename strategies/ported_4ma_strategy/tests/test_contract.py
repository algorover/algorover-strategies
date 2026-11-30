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
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_clear_exit", "_stop_hit"):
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



    def test_manual_hull_vwma_and_wma_by_bar(self):
        indicator = MOD.HullWeightedSignal(3, 3, 4)
        closes = [100, 102, 103, 98, 102, 105, 102]
        volumes = [10, 30, 10, 20, 20, 30, 20]
        expected = [0, 0, 0, 0, 1, 0, -1]
        for index, (close, volume) in enumerate(zip(closes, volumes)):
            self.assertEqual(indicator.update(close, volume), expected[index])
            if index == 4:
                self.assertAlmostEqual(indicator.hull, 302 / 3)
                self.assertAlmostEqual(indicator.vwma, 503 / 5)
                self.assertAlmostEqual(indicator.base, 101)
        self.assertAlmostEqual(indicator.hull, 1855 / 18)
        self.assertAlmostEqual(indicator.vwma, 723 / 7)
        self.assertAlmostEqual(indicator.base, 205 / 2)
        self.assertEqual(indicator.hull_half.maxlen, 1)
        zero = MOD.HullWeightedSignal(3, 3, 4)
        self.assertEqual([zero.update(price, 0) for price in closes], [0] * len(closes))
        with self.assertRaises(ValueError):
            Strategy(config(hull_length=1))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_fixed_bars_opposite_condition_only_closes_existing_position(self, approval, snapshot):
        settings = config(hull_length=3, volume_length=3, base_length=4)
        strategy, submitted, positions, working, _ = harness(settings)
        closes = [100, 102, 103, 98, 102, 105, 102]
        volumes = [10, 30, 10, 20, 20, 30, 20]
        for i, (price, volume) in enumerate(zip(closes, volumes)):
            opening = closes[i - 1] if i else closes[0]
            if i == 5:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 1.0, False)])
                positions.append(SimpleNamespace(avg_px_open=opening, quantity=1.0, side=PositionSide.LONG))
            strategy.on_bar(bar(settings, i, (opening, max(price, opening) + 1, min(price, opening) - 1, price, volume)))
            self.assertEqual(len(submitted), 0 if i < 4 else 1 if i < 6 else 2)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1.0, True))
        positions.clear()
        # 终结平仓后的新 K 线没有新信号，禁止延续旧反向信号。
        strategy.on_bar(bar(settings, 7, (102, 103, 101, 102, 30)))
        self.assertEqual(len(submitted), 2)
        snapshot.assert_called_once()
        approval.assert_called_once()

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
        settings = config(hull_length=3, volume_length=3, base_length=4)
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
