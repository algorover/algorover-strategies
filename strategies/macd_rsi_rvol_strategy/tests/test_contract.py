import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from algorover_backtest_core.order_sizing import ExposureSnapshot
from nautilus_trader.model.enums import OrderSide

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
            ("MARKET", OrderSide.SELL, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry"):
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

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_bar_signal_and_order_lifecycle(self, approval, snapshot):
        settings = config(rsi_length=2, fast_length=1, slow_length=2, macd_signal_length=2, relative_volume_length=3, entry_cash=300)
        strategy, submitted, positions, working, _ = harness(settings)
        # UTC 收盘时间；括号依次为 open、high、low、close、volume。
        prices = [(100, 101, 99, 100, 10), (100, 101, 98, 99, 10), (99, 100, 97, 98, 10), (98, 102, 97, 101, 100), (102, 103, 99, 100, 10)]
        entry = 3
        exit_index = 4
        for i, values in enumerate(prices):
            if i == entry + 1:
                # 独立撮合假设：市价单下个可成交点（此处为下一根开盘）成交。
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 2.97, False)])
                working.append("ENTRY")
                positions.append(SimpleNamespace(avg_px_open=values[0], quantity=1.0))
                # 此夹具的剩余量在同一开盘 tick 完成，收盘时无在途订单。
                working.clear()
                positions[0].quantity = 2.97
            strategy.on_bar(bar(settings, i, values))
            if i < entry:
                self.assertEqual(submitted, [])
            elif i < exit_index:
                self.assertEqual(len(submitted), 1)
            else:
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 2.97, True))
        self.assertEqual(len(submitted), 2)
        # 下一开盘市价卖出后，仓位归零；重复/旧 bar 不会再次下单。
        positions.clear()
        strategy.on_bar(bar(settings, exit_index, prices[exit_index]))
        self.assertFalse(positions)
        self.assertEqual(len(submitted), 2)
        approval.assert_called_once()
        self.assertEqual(approval.call_args.kwargs["context"]["quantity"], 2.97)
        snapshot.assert_called_once()

    @patch.object(MOD, "account_exposure_snapshot")
    def test_current_equity_and_exposure_rejections(self, snapshot):
        strategy, submitted, _, _, _ = harness(config(entry_cash=300))
        for equity, gross, reserved in ((1000, 800, 0), (1000, 0, 800), (600, 350, 0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved):
                snapshot.return_value = ExposureSnapshot(equity, gross, reserved)
                from contextlib import redirect_stdout
                from io import StringIO
                output = StringIO()
                with redirect_stdout(output):
                    strategy._submit_entry(100)
                payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
                self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
                self.assertEqual(payload["strategy_slug"], MOD.STRATEGY_SLUG)
                self.assertEqual(payload["error"], {
                    "code": "order_sizing_exposure_limit_exceeded",
                    "effect": "known_no_effect", "retry_safe": False, "recovery": "correct_input",
                    "source_code": "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED",
                })
                self.assertEqual(payload["context"]["maximum_notional"], equity)
        self.assertEqual(submitted, [])

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    def test_rejected_order_does_not_repeat_without_new_signal(self, snapshot):
        settings = config(rsi_length=2, fast_length=1, slow_length=2, macd_signal_length=2, relative_volume_length=3, entry_cash=300)
        strategy, submitted, _, _, inflight = harness(settings)
        prices = [(100, 101, 99, 100, 10), (100, 101, 98, 99, 10), (99, 100, 97, 98, 10), (98, 102, 97, 101, 100), (102, 103, 99, 100, 10)]
        for i in range(3 + 1):
            strategy.on_bar(bar(settings, i, prices[i]))
        self.assertEqual(len(submitted), 1)
        inflight.append("ENTRY")
        entry_bar = prices[3]
        strategy.on_bar(bar(settings, 3 + 1, entry_bar))
        inflight.clear()  # Runtime 已确认这笔订单拒绝，策略不自动补单。
        strategy.on_bar(bar(settings, 3 + 2, entry_bar))
        self.assertEqual(len(submitted), 1)
        snapshot.assert_called_once()

    def test_adapted_stop_uses_actual_partial_position(self):
        settings = config(rsi_length=2, fast_length=1, slow_length=2, macd_signal_length=2, relative_volume_length=3, entry_cash=300)
        strategy, submitted, positions, working, _ = harness(settings)
        positions.append(SimpleNamespace(avg_px_open=100.0, quantity=0.75))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(settings, 1, (90, 91, 88, 89, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        strategy.on_bar(bar(settings, 2, (89, 100, 88, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        # 撤单在途又成交了 0.25；终结后即使价格回升也要退出实际的 1.0。
        positions[0].quantity = 1.0
        working.clear()
        strategy.on_bar(bar(settings, 3, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1"), ("MARKET", OrderSide.SELL, 1.0, True)])
        strategy.on_bar(bar(settings, 4, (99, 100, 98, 99, 10)))
        self.assertEqual(len(submitted), 2)




    def test_manual_rsi_macd_and_relative_volume_values(self):
        settings = config(rsi_length=2, fast_length=1, slow_length=2, macd_signal_length=2,
                          relative_volume_length=3)
        signal = MOD.MacdRsiRvolSignal(settings)
        data = [(100, 10), (99, 10), (98, 10), (101, 100), (100, 10)]
        expected = [
            ((False, False), None, 0, None),
            ((False, False), None, -1 / 9, None),
            ((False, False), 0, -2 / 27, 1),
            ((True, False), 75, 11 / 27, 2.5),
            ((False, True), 50, -40 / 243, 0.25),
        ]
        for (close, volume), (wanted_signal, *values) in zip(data, expected):
            self.assertEqual(signal.update(close, volume), wanted_signal)
            for actual, wanted in zip(signal.previous, values):
                if wanted is None:
                    self.assertIsNone(actual)
                else:
                    self.assertAlmostEqual(actual, wanted)
