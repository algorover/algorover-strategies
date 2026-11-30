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
            make_price=lambda value: round(value, 4),
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            order=lambda order_id: SimpleNamespace(is_reduce_only=True, tags=["source-exit"] if order_id.startswith("S") else []),

            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
            stop_market=lambda **kwargs: ("STOP", kwargs["order_side"], kwargs["quantity"], kwargs["trigger_price"], kwargs["reduce_only"]),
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
        "on_position_opened", "on_position_changed", "on_save", "on_load",
    ):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy._direction = Strategy._direction
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 300000000000,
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
        self.assertEqual(manifest["required_order_types"], ["MARKET", "STOP_MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["BINANCE"]["taker_fee_bps"], 5,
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
    def bars():
        """四段 30 分钟切片，覆盖首次 EMA、连续同向与反向。"""
        previous = 100
        for group in ((100, 100), (102, 104), (105, 106), (102, 100)):
            for offset, close in enumerate((previous,) * 4 + group):
                opening = previous if offset == 4 else group[0] if offset == 5 else close
                yield opening, max(previous, opening, close) + 1, min(previous, opening, close) - 1, close, 10
            previous = group[-1]

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(104, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_boundaries_latched_stop_resizing_and_cancel_before_flip(self, approved, snapshot):
        settings = config(basis_length=2, trend_length=2, atr_length=2, atr_multiplier=1)
        strategy, submitted, positions, working, _ = harness(settings)
        event = SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S1")
        position = SimpleNamespace(avg_px_open=104, quantity=0.4, side=PositionSide.LONG)
        entry = SimpleNamespace(is_reduce_only=False, client_order_id="E1", tags=[])
        for index, sample in enumerate(self.bars(), 1):
            strategy.on_bar(bar(settings, index, sample))
            if index < 12:
                self.assertFalse(submitted)
            if index == 12:
                self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 1, False)])
                self.assertAlmostEqual(strategy._protection[1], 98.5)
                working.append(entry)
                positions.append(position)
                strategy.on_position_opened(event)
                self.assertEqual(submitted[-1], ("STOP", OrderSide.SELL, 0.4, 98.5, True))
                working.append(SimpleNamespace(
                    is_reduce_only=True, client_order_id="S1", tags=["source-exit"],
                    trigger_price=98.5, leaves_qty=0.4,
                ))
                position.quantity = 1
                working.remove(entry)
                strategy.on_position_changed(event)
                self.assertEqual(submitted[-1], ("CANCEL", "S1"))
                working.clear()
                strategy.on_order_canceled(event)
                self.assertEqual(submitted[-1], ("STOP", OrderSide.SELL, 1, 98.5, True))
                working.append(SimpleNamespace(
                    is_reduce_only=True, client_order_id="S2", tags=["source-exit"],
                    trigger_price=98.5, leaves_qty=1,
                ))
            if index == 17:
                self.assertEqual(submitted[-1], ("STOP", OrderSide.SELL, 1, 98.5, True))
            if index == 18:
                self.assertEqual(submitted[-1], ("CANCEL", "S2"))
                working.clear()
                strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S2"))
                self.assertEqual(submitted[-1], ("STOP", OrderSide.SELL, 1, 102.2109, True))
                working.append(SimpleNamespace(
                    is_reduce_only=True, client_order_id="S3", tags=["source-exit"],
                    trigger_price=102.2109, leaves_qty=1,
                ))
            if index == 24:
                self.assertEqual(submitted[-1], ("CANCEL", "S3"))
                # 撤单竞争期间原生止损已成交一部分，仅退出剩余实仓。
                position.quantity = 0.6
                working.clear()
                strategy.on_order_canceled(SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="S3"))
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.6, True))
                positions.clear()
                strategy.on_position_closed(event)
                self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1.04, False))
        self.assertEqual(snapshot.call_count, 2)

    def test_missing_constituent_disables_that_half_hour_signal(self):
        settings = config(basis_length=2, trend_length=2, atr_length=2, atr_multiplier=1)
        signal = MOD.TwoCandleSignal(settings)
        active = []
        for index, sample in enumerate(self.bars(), 1):
            if index == 9:
                continue
            current = bar(settings, index, sample)
            direction, trigger = signal.update(current.open, current.high, current.low, current.close, current.ts_event)
            if direction:
                active.append(index)
        self.assertEqual(active, [18, 24])
