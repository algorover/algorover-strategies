import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_123_reversal_kst import Combo123ReversalKst, Combo123ReversalKstConfig
from strategies.combo_123_reversal_kst.strategy import (
    _KstDirection,
    _SmoothedRateOfChange,
    reversal123_state,
)


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2.0:.2f}"),
        low=Price.from_str(f"{close - 2.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class Combo123ReversalKstTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = Combo123ReversalKstConfig(
            initial_capital=100000,
            order_fraction=0.3,
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            trade_reverse=False,
        )
        strategy = Combo123ReversalKst(config)
        self.assertEqual(strategy.config.stochastic_period, 14)
        self.assertFalse(strategy.config.trade_reverse)

    def test_reversal_state_is_sticky_and_directionally_faithful(self):
        long_state = reversal123_state(
            (98.0, 99.0, 100.0),
            fast=55.0,
            slow=60.0,
            level=50.0,
            previous=0,
        )
        self.assertEqual(long_state, 1)
        self.assertEqual(
            reversal123_state(
                (100.0, 101.0, 102.0),
                fast=40.0,
                slow=45.0,
                level=50.0,
                previous=long_state,
            ),
            1,
        )
        self.assertEqual(
            reversal123_state(
                (102.0, 101.0, 100.0),
                fast=45.0,
                slow=40.0,
                level=50.0,
                previous=long_state,
            ),
            -1,
        )

    def test_smoothed_roc_uses_source_formula_and_full_window(self):
        indicator = _SmoothedRateOfChange(2, 2)
        for close in (100.0, 105.0, 110.0):
            indicator.update(close)
        self.assertIsNone(indicator.value)
        indicator.update(120.0)
        expected = ((110.0 / 100.0 - 1.0) * 100.0 + (120.0 / 105.0 - 1.0) * 100.0) / 2.0
        self.assertAlmostEqual(indicator.value, expected)

    def test_kst_initializes_after_longest_roc_smoothing_path(self):
        indicator = _KstDirection()
        for close in range(100, 134):
            indicator.update(float(close))
        self.assertFalse(indicator.initialized)
        indicator.update(134.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.position, 1)

    def test_synthetic_bars_warm_up_without_trading(self):
        config = Combo123ReversalKstConfig(
            initial_capital=100000,
            order_fraction=0.3,
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Combo123ReversalKst(config)
        result = None
        for index in range(40):
            result = strategy._advance(_bar(100.0 + index, index + 1), trade=False)
        self.assertIn(result, (-1, 0, 1))
        self.assertEqual(strategy._reversal_position, 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = Combo123ReversalKstConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("combo_123_reversal_kst", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, Combo123ReversalKst)
        self.assertIs(descriptor.config_cls, Combo123ReversalKstConfig)



class V3RebalanceTests(unittest.TestCase):
    def _fake(self, state, pending, close, enter, cancel):
        from types import SimpleNamespace

        trade_id = "BTCUSDT-PERP.BINANCE"
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id=trade_id),
            id="strategy-1",
            portfolio=SimpleNamespace(
                is_net_long=lambda _: state["long"],
                is_net_short=lambda _: state["short"],
            ),
            cache=SimpleNamespace(
                orders_open=lambda **_: pending[:],
                orders_inflight=lambda **_: pending[:],
            ),
            close_all_positions=close,
            _enter=enter,
            cancel_order=cancel,
        )
        fake._pending_orders = lambda: Combo123ReversalKst._pending_orders(fake)
        return fake

    def test_close_then_open_and_retry_after_rejection(self) -> None:
        """反手只平一次旧仓，退出成交后可按真实空仓重新开仓。"""
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide

        state = {"long": False, "short": True}
        pending = []
        close, enter, cancel = Mock(), Mock(), Mock()
        fake = self._fake(state, pending, close, enter, cancel)
        Combo123ReversalKst._rebalance(fake, 1, 100.0)
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()
        exit_order = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=True, is_pending_cancel=False, is_inflight=False, is_open=True, is_active_local=False)
        pending.append(exit_order)
        Combo123ReversalKst._rebalance(fake, 1, 100.0)
        close.assert_called_once()
        cancel.assert_not_called()
        pending.clear()
        state["short"] = False
        matching = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_inflight=False, is_open=True, is_active_local=False)
        pending.append(matching)
        Combo123ReversalKst._rebalance(fake, 1, 100.0)
        enter.assert_not_called()  # 同方向开仓单仍在途，不重复提交。
        pending.clear()
        Combo123ReversalKst._rebalance(fake, 1, 100.0)
        Combo123ReversalKst._rebalance(fake, 1, 100.0)
        self.assertEqual(enter.call_count, 2)  # 首次拒单后，下一根 bar 可重试。

    def test_zero_keeps_exit_and_waits_for_stale_entry_cancel(self) -> None:
        """归零只撤增仓单；异步取消期间不重复平仓或撤保护单。"""
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        state = {"long": True, "short": False}
        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        entry = TestExecStubs.make_submitted_order(
            order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
        )
        self.assertEqual(entry.status, OrderStatus.SUBMITTED)
        self.assertTrue(entry.is_inflight)
        exit_order = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True, is_pending_cancel=False, is_inflight=False, is_open=True, is_active_local=False)
        pending = [entry, exit_order]
        close, enter, cancel = Mock(), Mock(), Mock(
            side_effect=lambda order: order.apply(TestEventStubs.order_pending_cancel(order)),
        )
        fake = self._fake(state, pending, close, enter, cancel)
        Combo123ReversalKst._rebalance(fake, 0, 100.0)
        cancel.assert_called_once_with(entry)
        self.assertEqual(entry.status, OrderStatus.PENDING_CANCEL)
        Combo123ReversalKst._rebalance(fake, 0, 100.0)
        cancel.assert_called_once()
        close.assert_not_called()
        pending.remove(entry)  # 撤单确认，原退出委托仍在途。
        Combo123ReversalKst._rebalance(fake, 0, 100.0)
        cancel.assert_called_once()
        close.assert_not_called()
        pending.clear()
        Combo123ReversalKst._rebalance(fake, 0, 100.0)
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()

    def test_direction_change_cancels_old_entry_before_reconciling_fill(self) -> None:
        """旧 BUY 在目标 SELL 下先撤；若撤单前成交，则按真实多仓先退出。"""
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        state = {"long": False, "short": False}
        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        old_buy = TestExecStubs.make_submitted_order(
            order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
        )
        self.assertEqual(old_buy.status, OrderStatus.SUBMITTED)
        self.assertTrue(old_buy.is_inflight)
        pending = [old_buy]
        close, enter, cancel = Mock(), Mock(), Mock(
            side_effect=lambda order: order.apply(TestEventStubs.order_pending_cancel(order)),
        )
        fake = self._fake(state, pending, close, enter, cancel)
        Combo123ReversalKst._rebalance(fake, -1, 100.0)
        cancel.assert_called_once_with(old_buy)
        self.assertEqual(old_buy.status, OrderStatus.PENDING_CANCEL)
        enter.assert_not_called()
        Combo123ReversalKst._rebalance(fake, -1, 100.0)
        cancel.assert_called_once()  # 等待异步结果，不重复发送取消。
        state["long"] = True  # 撤单请求与旧开仓成交竞态。
        pending.clear()
        Combo123ReversalKst._rebalance(fake, -1, 100.0)
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()
        state["long"] = False
        Combo123ReversalKst._rebalance(fake, -1, 100.0)
        enter.assert_called_once_with(OrderSide.SELL, 100.0)

    def test_real_nautilus_cancellable_states(self) -> None:
        """真实 SUBMITTED/PENDING_UPDATE 可撤；撤销中及终态不重复撤单。"""
        from types import SimpleNamespace
        from unittest.mock import Mock, call
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        def submitted_order():
            return TestExecStubs.make_submitted_order(
                order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
            )

        submitted = submitted_order()
        updating = submitted_order()
        updating.apply(TestEventStubs.order_accepted(updating))
        updating.apply(TestEventStubs.order_pending_update(updating))
        canceling = submitted_order()
        canceling.apply(TestEventStubs.order_accepted(canceling))
        canceling.apply(TestEventStubs.order_pending_cancel(canceling))
        closed = submitted_order()
        closed.apply(TestEventStubs.order_accepted(closed))
        closed.apply(TestEventStubs.order_canceled(closed))
        self.assertEqual(
            [order.status for order in (submitted, updating, canceling, closed)],
            [OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE, OrderStatus.PENDING_CANCEL, OrderStatus.CANCELED],
        )
        pending = [submitted, updating, canceling, closed]
        close, enter, cancel = Mock(), Mock(), Mock()
        fake = self._fake({"long": False, "short": False}, pending, close, enter, cancel)
        Combo123ReversalKst._rebalance(fake, -1, 100.0)
        cancel.assert_has_calls([call(submitted), call(updating)])
        self.assertEqual(cancel.call_count, 2)
        close.assert_not_called()
        enter.assert_not_called()

    def test_snapshot_failure_does_not_block_reduce_only_exit(self) -> None:
        """开仓快照故障时，已有仓位仍走独立的 reduce-only 退出。"""
        from unittest.mock import Mock, patch

        state = {"long": True, "short": False}
        close, enter, cancel = Mock(), Mock(), Mock()
        fake = self._fake(state, [], close, enter, cancel)
        with patch("strategies.combo_123_reversal_kst.strategy.sizing_snapshot", side_effect=RuntimeError("snapshot unavailable")) as snapshot:
            Combo123ReversalKst._rebalance(fake, 0, 100.0)
        snapshot.assert_not_called()
        close.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        enter.assert_not_called()

    def test_sizing_counts_filled_and_reserved_exposure(self) -> None:
        """开仓按当前权益封顶，已有持仓和未成交开仓单分别占用额度。"""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        quantity = lambda value: SimpleNamespace(as_double=lambda: value)
        fake = SimpleNamespace(
            config=SimpleNamespace(
                instrument_id="BTCUSDT-PERP.BINANCE",
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            ),
            instrument=SimpleNamespace(
                multiplier=1.0,
                make_qty=lambda value, round_down: quantity(value),
                min_quantity=None,
                min_notional=None,
            ),
        )
        with patch("strategies.combo_123_reversal_kst.strategy.sizing_snapshot", return_value=(50000.0, 0.0, 0.0)) as snapshot, \
             patch("strategies.combo_123_reversal_kst.strategy.emit_order_sizing_approved") as approved, \
             patch("strategies.combo_123_reversal_kst.strategy.emit_order_sizing_rejection") as rejected:
            self.assertAlmostEqual(Combo123ReversalKst._quantity(fake, 100.0).as_double(), 150.0)
            approved.assert_called_once()
            self.assertEqual(approved.call_args.kwargs["context"]["target_notional"], 15000.0)
            snapshot.return_value = (50000.0, 50000.0, 0.0)
            self.assertIsNone(Combo123ReversalKst._quantity(fake, 100.0))
            self.assertEqual(rejected.call_args.kwargs["error"].code.canonical_code, "order_sizing_exposure_limit_exceeded")
            snapshot.return_value = (50000.0, 0.0, 50000.0)
            self.assertIsNone(Combo123ReversalKst._quantity(fake, 100.0))
            self.assertEqual(rejected.call_args.kwargs["error"].code.canonical_code, "order_sizing_exposure_limit_exceeded")

if __name__ == "__main__":
    unittest.main()
