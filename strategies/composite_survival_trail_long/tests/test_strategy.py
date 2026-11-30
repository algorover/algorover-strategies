import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.composite_survival_trail_long import CompositeSurvivalTrailLong, CompositeSurvivalTrailLongConfig


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = CompositeSurvivalTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = CompositeSurvivalTrailLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.30)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(80):
            close += 1500.0 if index % 3 else -900.0
            bar = _bar(
                self.bar_type,
                high=close + 1200.0,
                low=close - 1200.0,
                close=close,
                ts=index,
            )
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.composite_survival_trail_long.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3,
                                   max_total_exposure_fraction=0.3,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                                       min_notional=None, make_qty=Mock()),
        )
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0),
                                        (50000.0, 50000.0, 0.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, "sizing_snapshot", return_value=(equity, gross, reserved)), \
                 patch.object(module, "emit_order_sizing_rejection") as rejected:
                self.assertIsNone(cls._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                                 "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")


class V3ExitRetryTests(unittest.TestCase):
    """一次退出信号后的拒单不应消除退出意图。"""

    def test_exit_intent_retries_until_real_flat(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.composite_survival_trail_long.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        state = {"long": True}
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type,
                              close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"]),
            _advance=Mock(return_value={'entry': False, 'exit': False}),
            _pending_orders=lambda: [], _exit_requested=True,
            close_all_positions=Mock(), _enter=Mock(),
        )
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        state["long"] = False
        cls.on_bar(fake, bar)
        self.assertFalse(fake._exit_requested)

    def test_exit_cancels_opening_and_keeps_reduce_only(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.composite_survival_trail_long.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        opening = SimpleNamespace(is_reduce_only=False, is_open=False,
                                  is_inflight=True, is_active_local=False,
                                  is_pending_cancel=False)
        exit_order = SimpleNamespace(is_reduce_only=True)
        pending = [opening, exit_order]
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type)
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: True),
            _advance=Mock(return_value={'entry': False, 'exit': True}),
            _pending_orders=lambda: pending[:], _exit_requested=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        cls.on_bar(fake, bar)
        fake.cancel_order.assert_called_once_with(opening)
        fake.close_all_positions.assert_not_called()
        pending.clear()
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()

    def test_real_nautilus_pending_states_cancel_only_cancellable(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, call
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.identifiers import InstrumentId
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.composite_survival_trail_long.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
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
        bar_type = object()
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: True),
            _advance=Mock(return_value={'entry': False, 'exit': True}),
            _pending_orders=lambda: [submitted, updating, canceling, closed],
            _exit_requested=False, cancel_order=Mock(),
            close_all_positions=Mock(), _enter=Mock(),
        )
        cls.on_bar(fake, SimpleNamespace(bar_type=bar_type))
        self.assertEqual(fake.cancel_order.call_args_list,
                         [call(submitted), call(updating)])

    def test_flat_exit_signal_cancels_pending_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.composite_survival_trail_long.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        opening = SimpleNamespace(is_reduce_only=False, is_open=False,
                                  is_inflight=True, is_active_local=False,
                                  is_pending_cancel=False)
        pending = [opening]
        bar_type = object()
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False),
            _advance=Mock(return_value={'entry': False, 'exit': True}),
            _pending_orders=lambda: pending[:], _exit_requested=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        cls.on_bar(fake, SimpleNamespace(bar_type=bar_type))
        self.assertTrue(fake._exit_requested)
        fake.cancel_order.assert_called_once_with(opening)
        fake._enter.assert_not_called()
        pending.clear()
        cls.on_bar(fake, SimpleNamespace(bar_type=bar_type))
        self.assertFalse(fake._exit_requested)
        fake._enter.assert_not_called()
