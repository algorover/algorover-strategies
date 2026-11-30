from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.combo_123_reversal_t3.strategy import Combo123ReversalT3
from strategies.combo_123_reversal_t3.strategy import Combo123ReversalT3Config
from strategies.combo_123_reversal_t3.strategy import ComboSignalState
from strategies.combo_123_reversal_t3.strategy import combined_position
from strategies.combo_123_reversal_t3.strategy import reversal_position
from strategies.combo_123_reversal_t3.strategy import stochastic_value


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")



def resolve_strategy(name: str):
    """在当前仓库根解析策略，避免读取 Live 用户目录。"""
    return _resolve_strategy(name, strategies_root=Path(__file__).parents[2])


class Combo123ReversalT3Tests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = Combo123ReversalT3Config(
            initial_capital=100000,
            order_fraction=0.3,
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            t3_length=5,
            t3_volume_factor=0.7,
            reverse=False,
            warmup_days=2,
        )
        strategy = Combo123ReversalT3(config)
        self.assertEqual(strategy.config.length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(strategy.config.t3_length, 5)
        self.assertAlmostEqual(float(strategy.config.t3_volume_factor), 0.7)
        self.assertFalse(strategy.config.reverse)

    def test_stochastic_uses_current_close_and_window_extremes(self) -> None:
        self.assertEqual(stochastic_value(15.0, [12.0, 20.0], [10.0, 11.0]), 50.0)
        self.assertEqual(stochastic_value(10.0, [10.0, 10.0], [10.0, 10.0]), 0.0)

    def test_reversal_conditions_and_persistence_match_source(self) -> None:
        self.assertEqual(
            reversal_position(closes=[90.0, 100.0, 105.0], fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal_position(closes=[100.0, 90.0, 85.0], fast=40.0, slow=30.0, level=50.0, previous=1),
            -1,
        )
        self.assertEqual(
            reversal_position(closes=[90.0, 91.0, 92.0], fast=60.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_combined_position_requires_alignment_and_supports_reverse(self) -> None:
        self.assertEqual(combined_position(1, 1, False), 1)
        self.assertEqual(combined_position(-1, -1, False), -1)
        self.assertEqual(combined_position(1, -1, False), 0)
        self.assertEqual(combined_position(1, 1, True), -1)

    def test_signal_state_waits_for_full_stochastic_smoothing(self) -> None:
        state = ComboSignalState(
            length=3,
            k_smoothing=2,
            d_length=2,
            level=50.0,
            t3_length=2,
            t3_volume_factor=0.7,
            reverse=False,
        )
        self.assertIsNone(state.update(high=11.0, low=9.0, close=10.0))
        self.assertIsNone(state.update(high=10.0, low=8.0, close=9.0))
        self.assertIsNone(state.update(high=12.0, low=9.0, close=11.0))
        self.assertIsNone(state.update(high=13.0, low=10.0, close=12.0))
        self.assertIsNotNone(state.update(high=14.0, low=11.0, close=13.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = Combo123ReversalT3Config(**values)
        strategy = Combo123ReversalT3(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, Combo123ReversalT3)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("combo_123_reversal_t3")
        self.assertIs(descriptor.strategy_cls, Combo123ReversalT3)
        self.assertIs(descriptor.config_cls, Combo123ReversalT3Config)


if __name__ == "__main__":
    unittest.main()


class V3ContractTests(unittest.TestCase):
    """覆盖反手、撤单与受管敞口的真实分支。"""

    def setUp(self) -> None:
        from importlib import import_module
        from nautilus_trader.trading.strategy import Strategy
        self.module = import_module("strategies.combo_123_reversal_t3.strategy")
        self.cls = next(obj for obj in vars(self.module).values()
                        if isinstance(obj, type) and obj.__module__ == self.module.__name__
                        and issubclass(obj, Strategy))

    def _fake(self, state, pending):
        from types import SimpleNamespace
        from unittest.mock import Mock
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            id="strategy-1",
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            cache=SimpleNamespace(orders_open=lambda **_: pending[:],
                                  orders_inflight=lambda **_: pending[:]),
            close_all_positions=Mock(), _enter=Mock(), cancel_order=Mock(),
        )
        fake._pending_orders = lambda: self.cls._pending_orders(fake)
        return fake

    def test_reverse_closes_then_retries_exit_and_open(self) -> None:
        state = {"long": False, "short": True}
        fake = self._fake(state, [])
        self.cls._rebalance(fake, 1, 100.0)
        fake.close_all_positions.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        fake._enter.assert_not_called()
        # 平仓拒绝后目标仍存在；下根 bar 重试平仓。
        self.cls._rebalance(fake, 1, 100.0)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        state["short"] = False
        self.cls._rebalance(fake, 1, 100.0)
        fake._enter.assert_called_once()

    def test_zero_cancels_inflight_open_but_keeps_reduce_only(self) -> None:
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        opening = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_open=False, is_inflight=True,
                                  is_active_local=False, is_pending_cancel=False)
        exit_order = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=True,
                                     is_open=True, is_inflight=False,
                                     is_active_local=False, is_pending_cancel=False)
        pending = [opening, exit_order]
        fake = self._fake({"long": True, "short": False}, pending)
        self.cls._rebalance(fake, 0, 100.0)
        fake.cancel_order.assert_called_once_with(opening)
        fake.close_all_positions.assert_not_called()
        pending.clear()
        self.cls._rebalance(fake, 0, 100.0)
        fake.close_all_positions.assert_called_once()

    def test_existing_exposure_rejects_new_opening(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        method = self.cls._quantity if hasattr(self.cls, "_quantity") else self.cls._qty
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3, max_total_exposure_fraction=1.0,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                       make_qty=Mock()),
        )
        with patch.object(self.module, "sizing_snapshot", return_value=(100000.0, 80000.0, 0.0)), \
             patch.object(self.module, "emit_order_sizing_rejection") as rejected:
            self.assertIsNone(method(fake, 100.0))
        self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                         "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_real_nautilus_cancellable_states(self) -> None:
        """真实 SUBMITTED/PENDING_UPDATE 可撤，PENDING_CANCEL 与终态不重复撤。"""
        from types import SimpleNamespace
        from unittest.mock import call
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.identifiers import InstrumentId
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
        self.assertEqual([o.status for o in (submitted, updating, canceling, closed)],
                         [OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE,
                          OrderStatus.PENDING_CANCEL, OrderStatus.CANCELED])
        pending = [submitted, updating, canceling, closed]
        fake = self._fake({"long": False, "short": False}, pending)
        self.cls._rebalance(fake, -1, 100.0)
        fake.cancel_order.assert_has_calls([call(submitted), call(updating)])
        self.assertEqual(fake.cancel_order.call_count, 2)
        fake._enter.assert_not_called()
