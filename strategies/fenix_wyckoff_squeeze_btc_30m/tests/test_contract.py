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
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry", "_clear_exit", "_stop_hit", "_source_exit", "on_save", "on_load", "on_position_closed"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 1800000000000,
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

    @staticmethod
    def reduced_windows():
        return config(
            tci_length=5, tci_smooth=2, money_rsi_length=3, regression_length=3, band_length=3,
            band_multiple=2, channel_multiple=2, squeeze_lookback=4, trend_length=2,
            hull_length=4, atr_length=2, atr_stop_multiple=2, atr_target_multiple=5,
            risk_fraction=0.05, max_hold_bars=2, exit_slope_bars=20, rank_length=3,
            rank_low=0, rank_high=100, adx_length=3, adx_threshold=1,
        )

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_squeeze_release_sizes_both_sides_then_market_age_exit(self, approved, snapshot):
        settings = self.reduced_windows()
        for direction, opening, closing, source_qty, position_side in (
            (1, OrderSide.BUY, OrderSide.SELL, 4.06, PositionSide.LONG),
            (-1, OrderSide.SELL, OrderSide.BUY, 4.06, PositionSide.SHORT),
        ):
            with self.subTest(direction=direction):
                strategy, submitted, positions, _, _ = harness(settings)
                closes = [100 + direction * (0.1 if i % 2 else -0.1) for i in range(20)]
                closes += [100 + direction * delta for delta in (12, 13, 14)]
                for index, price in enumerate(closes):
                    strategy.on_bar(bar(settings, index, (price, price + 0.1, price - 0.1, price, 100)))
                    if index < 20:
                        self.assertFalse(submitted)
                    elif index == 20:
                        # ATR 种子与逐根递推给出约 6.15，1000×5%/(2×6.15) 后按步长向下。
                        self.assertEqual(submitted, [("MARKET", opening, source_qty, False)])
                        self.assertAlmostEqual(strategy._entry_atr, 6.15, places=5)
                        self.assertAlmostEqual(strategy._target, price + direction * 30.75, places=5)
                        positions.append(SimpleNamespace(avg_px_open=price, quantity=3.75, side=position_side))
                    elif index == 21:
                        self.assertEqual(len(submitted), 1)
                        self.assertAlmostEqual(strategy._trail, price - direction * 12.30, places=5)
                self.assertEqual(submitted[-1], ("MARKET", closing, 3.75, True))
        self.assertEqual(snapshot.call_count, 2)

    def test_roundtrip_source_anchor_and_exits(self):
        strategy, _, _, _, _ = harness(self.reduced_windows())
        strategy._entry_atr, strategy._trail, strategy._target, strategy._bars_held = 2, 95, 110, 1
        restored, _, _, _, _ = harness(self.reduced_windows())
        restored.on_load(strategy.on_save())
        long = SimpleNamespace(side=PositionSide.LONG)
        self.assertFalse(restored._source_exit(long, 104, False, False))
        self.assertEqual(restored._trail, 100)
        self.assertTrue(restored._source_exit(long, 100, False, False))
        self.assertTrue(restored._source_exit(long, 110, False, False))
        self.assertTrue(restored._source_exit(long, 105, True, False))
