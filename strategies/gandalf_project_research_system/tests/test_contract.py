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
            limit=lambda **kwargs: ("LIMIT", kwargs["order_side"], kwargs["quantity"], kwargs["price"], kwargs.get("reduce_only", False)),
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        modify_order=lambda order, *, quantity, price: submitted.append(
            ("MODIFY", order.client_order_id, quantity, price)
        ),
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in (
        "on_reset", "on_bar", "_process_bar", "_submit_entry", "_state", "_reconcile_exit",
        "on_order_accepted", "on_order_canceled", "on_order_cancel_rejected", "on_order_rejected", "on_position_changed",
    ):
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
    def test_default_preset(self):
        settings = config()
        self.assertEqual(str(settings.instrument_id), "BTCUSDT-PERP.BINANCE")
        self.assertEqual(Strategy(settings).config.entry_cash, 10000)
        self.assertEqual(settings.source_fixed_quantity, 0)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        self.assertEqual(manifest["required_order_types"], ["MARKET", "LIMIT"])
        self.assertEqual(manifest["distribution"], "all")
        with self.assertRaises(ValueError):
            Strategy(config(source_fixed_quantity=-1.0))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(100000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_signal_prices_and_resting_order_amend(self, approved, snapshot):
        settings = config()
        strategy, submitted, _, working, _ = harness(settings)
        signal = MOD.CandlePattern()
        closes = [120, 115, 110, 105, 100, 130]
        expected = [(False, False), (False, False), (False, False), (True, False), (True, False), (False, False)]
        for i, (close, expected_state) in enumerate(zip(closes, expected)):
            self.assertEqual(signal.update(close, close + 1, close - 1, close), expected_state)
            strategy.on_bar(bar(settings, i, (close, close + 1, close - 1, close, 1)))
            if i < 3:
                self.assertFalse(submitted)
            if i == 3:
                working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1", price=103.92, quantity=95.23))
        self.assertEqual(submitted, [
            ("LIMIT", OrderSide.BUY, 95.23, 103.92, False),
            ("MODIFY", "E1", 100, 98.92),
        ])
        self.assertEqual(snapshot.call_args_list[0].kwargs["exclude_order_ids"], ())
        self.assertEqual(snapshot.call_args_list[1].kwargs["exclude_order_ids"], ("E1",))
        self.assertEqual(approved.call_count, 2)

    def test_profit_count_ignores_first_occupied_bar_and_cancels_rest(self):
        settings = config(max_profit_closes=2, max_bars=8)
        strategy, submitted, positions, working, inflight = harness(settings)
        positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=0.7))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        for i, close in enumerate([101, 101, 99, 101]):
            strategy.on_bar(bar(settings, i, (close, close + 1, close - 1, close, 1)))
            if i < 3:
                self.assertFalse(submitted)
        self.assertEqual(submitted, [("CANCEL", "E1")])
        working.clear()
        inflight.append(SimpleNamespace(is_reduce_only=False))
        event = SimpleNamespace(instrument_id=settings.instrument_id, client_order_id="E1")
        strategy.on_position_changed(event)
        self.assertEqual(len(submitted), 1)
        inflight.clear()
        positions[0].quantity = 0.9
        strategy.cache.order = lambda _: SimpleNamespace(is_reduce_only=False)
        strategy.on_order_canceled(event)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.9, True))

    def test_age_uses_first_occupied_bar_as_zero_and_risk_exit_still_waits(self):
        settings = config(max_bars=2, max_profit_closes=20, alternate_exit=False)
        strategy, submitted, positions, working, _ = harness(settings)
        positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=1))
        for i in range(3):
            strategy.on_bar(bar(settings, i, (100, 101, 99, 100, 1)))
            self.assertEqual(len(submitted), int(i == 2))
        strategy, submitted, positions, working, _ = harness(settings)
        positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=0.5))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(settings, 1, (90, 91, 89, 90, 1)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        positions[0].quantity = 0.8
        working.clear()
        strategy.on_bar(bar(settings, 2, (99, 100, 98, 99, 1)))
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 0.8, True))

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 990))
    @patch.object(MOD, "emit_order_sizing_rejection")
    def test_opening_gate_keeps_other_pending_exposure(self, rejection, snapshot):
        strategy, submitted, _, _, _ = harness(config(source_fixed_quantity=1.0))
        strategy._submit_entry(100, 99)
        self.assertFalse(submitted)
        self.assertEqual(rejection.call_count, 1)

    def test_pattern_exit_at_profit_depends_on_alternate_exit(self):
        prices = [(105, 106, 104, 105, 1), (100, 101, 99, 100, 1),
                  (100, 101, 99, 100, 1), (95, 96, 88, 95, 1),
                  (101, 102, 100, 101, 1)]
        for alternate in (True, False):
            with self.subTest(alternate=alternate):
                settings = config(alternate_exit=alternate)
                strategy, submitted, positions, _, _ = harness(settings)
                positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=1))
                for i, values in enumerate(prices):
                    strategy.on_bar(bar(settings, i, values))
                    if i < 4:
                        self.assertFalse(submitted)
                self.assertEqual(submitted, [("MARKET", OrderSide.SELL, 1, True)] if alternate else [])

    def test_pending_open_is_canceled_when_confirmed_after_risk_exit(self):
        settings = config()
        strategy, submitted, positions, working, inflight = harness(settings)
        positions.append(SimpleNamespace(side=PositionSide.LONG, avg_px_open=100, quantity=0.5))
        entry = SimpleNamespace(is_reduce_only=False, client_order_id="E1")
        inflight.append(entry)
        strategy.on_bar(bar(settings, 1, (90, 91, 89, 90, 1)))
        self.assertFalse(submitted)
        inflight.clear()
        working.append(entry)
        strategy.on_order_accepted(SimpleNamespace(instrument_id=settings.instrument_id))
        self.assertEqual(submitted, [("CANCEL", "E1")])
