import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.combo_momentum_reversal_dual_rail_matching import (
    ComboMomentumReversalDualRailMatching,
    ComboMomentumReversalDualRailMatchingConfig,
)
from strategies.combo_momentum_reversal_dual_rail_matching.strategy import ComboSignalEngine


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = ComboMomentumReversalDualRailMatchingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            r=32,
            ecsi_length=1,
            big_point_value=1.0,
            smooth_length=5,
            sell_zone=0.06,
            buy_zone=0.02,
            reverse=False,
        )
        strategy = ComboMomentumReversalDualRailMatching(config)
        self.assertEqual(strategy.config.length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.ecsi_length, 1)
        self.assertFalse(strategy.config.reverse)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = ComboMomentumReversalDualRailMatchingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])

    def test_signal_legs_require_matching_persistent_states(self) -> None:
        engine = ComboSignalEngine(
            length=1,
            k_smoothing=1,
            d_length=1,
            level=50.0,
            r=1,
            ecsi_length=1,
            big_point_value=1.0,
            smooth_length=1,
            sell_zone=0.06,
            buy_zone=0.02,
            reverse=False,
        )
        engine.reversal_position = 1
        engine.ecsi_position = 1
        engine._csi.append(1.0)
        engine._raw_stoch.append(50.0)
        engine._fast_stoch.append(50.0)
        engine._highs.append(101.0)
        engine._lows.append(99.0)
        engine._closes.extend([99.0, 100.0])
        signal = engine.update(101.0, 99.0, 100.0)
        self.assertEqual(signal, 1)
        engine.ecsi_position = -1
        signal = engine.update(101.0, 99.0, 100.0)
        self.assertEqual(signal, 0)


if __name__ == "__main__":
    unittest.main()


class V3ContractTests(unittest.TestCase):
    """验证真实目标收敛和当前敞口拒单，不依赖策略指标值。"""

    def setUp(self) -> None:
        from importlib import import_module
        from nautilus_trader.trading.strategy import Strategy
        self.module = import_module("strategies.combo_momentum_reversal_dual_rail_matching.strategy")
        self.cls = next(obj for obj in vars(self.module).values()
                        if isinstance(obj, type) and obj.__module__ == self.module.__name__
                        and issubclass(obj, Strategy))

    def _fake(self, state, pending):
        from types import SimpleNamespace
        from unittest.mock import Mock
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"), id="strategy-1",
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            cache=SimpleNamespace(orders_open=lambda **_: pending[:],
                                  orders_inflight=lambda **_: pending[:]),
            close_all_positions=Mock(), _enter=Mock(), cancel_order=Mock(),
        )
        fake._pending_orders = lambda: self.cls._pending_orders(fake)
        return fake

    def test_reverse_waits_until_flat_and_retries_rejected_close(self) -> None:
        state = {"long": False, "short": True}
        fake = self._fake(state, [])
        self.cls._rebalance(fake, 1, 100.0)
        self.cls._rebalance(fake, 1, 100.0)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        fake._enter.assert_not_called()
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

    def test_existing_position_and_reserved_order_reject_opening(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        method = self.cls._quantity if hasattr(self.cls, "_quantity") else self.cls._qty
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3, max_total_exposure_fraction=0.3,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                       make_qty=Mock()),
        )
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0),
                                        (50000.0, 50000.0, 0.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(self.module, "sizing_snapshot", return_value=(equity, gross, reserved)), \
                 patch.object(self.module, "emit_order_sizing_rejection") as rejected:
                self.assertIsNone(method(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                                 "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")


    def test_real_nautilus_pending_cancel_states(self) -> None:
        """真实委托状态：在途可撤，已请求撤销与终态不重复撤。"""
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
        fake = self._fake({"long": True, "short": False},
                          [submitted, updating, canceling, closed])
        self.cls._rebalance(fake, 0, 100.0)
        self.assertEqual(fake.cancel_order.call_args_list,
                         [call(submitted), call(updating)])
