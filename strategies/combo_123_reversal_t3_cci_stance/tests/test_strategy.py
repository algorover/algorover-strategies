import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.combo_123_reversal_t3_cci_stance import Combo123ReversalT3CciStance, Combo123ReversalT3CciStanceConfig


def _bar(close: float, ts: int, *, high: float | None = None, low: float | None = None, volume: int = 100) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    hi = high if high is not None else close + 1.0
    lo = low if low is not None else close - 1.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = Combo123ReversalT3CciStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Combo123ReversalT3CciStance(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_synthetic_bars(self):
        config = Combo123ReversalT3CciStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Combo123ReversalT3CciStance(config)
        for i in range(30):
            strategy._advance(_bar(100.0 + i * 0.3, i * 1_000_000_000), trade=False)


if __name__ == "__main__":
    unittest.main()


class V3ContractTests(unittest.TestCase):
    """验证真实目标收敛和当前敞口拒单，不依赖策略指标值。"""

    def setUp(self) -> None:
        from importlib import import_module
        from nautilus_trader.trading.strategy import Strategy
        self.module = import_module("strategies.combo_123_reversal_t3_cci_stance.strategy")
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
