import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.comprehensive_momentum_ema_macd_rsi_atr_flip import (
    ComprehensiveMomentumEmaMacdRsiAtrFlip,
    ComprehensiveMomentumEmaMacdRsiAtrFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ComprehensiveMomentumEmaMacdRsiAtrFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_short_length=5,
            ema_long_length=8,
            macd_fast_length=5,
            macd_slow_length=8,
            macd_signal_length=3,
            rsi_length=5,
            atr_length=5,
        )
        self.strategy = ComprehensiveMomentumEmaMacdRsiAtrFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_multiplier, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 500.0 if index % 2 else -200.0
            bar = _bar(
                self.bar_type,
                high=close + 800.0,
                low=close - 800.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 30:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.comprehensive_momentum_ema_macd_rsi_atr_flip.strategy")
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

    def test_snapshot_failure_keeps_original_exception(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from strategies.comprehensive_momentum_ema_macd_rsi_atr_flip import strategy as module
        fake = SimpleNamespace(instrument=object())
        with patch.object(module, "sizing_snapshot", side_effect=RuntimeError("snapshot unavailable")), \
             patch.object(module, "emit_order_sizing_rejection") as rejected:
            with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
                module.ComprehensiveMomentumEmaMacdRsiAtrFlip._qty(fake, 100.0)
            rejected.assert_not_called()


class V3OrderFlowTests(unittest.TestCase):
    """ATR 保护和反手均以真实持仓收敛。"""

    def _fake(self, state, signals, pending=None):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from strategies.comprehensive_momentum_ema_macd_rsi_atr_flip.strategy import ComprehensiveMomentumEmaMacdRsiAtrFlip
        bar_type = object()
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE", atr_multiplier=1.5),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            _advance=lambda *_args, **_kwargs: signals["value"],
            _pending_orders=lambda: list(pending or []),
            _atr=SimpleNamespace(value=10.0),
            _stop_price=90.0, _take_profit_price=110.0,
            _exit_requested=False, _pending_target=0,
            _sizing_blocked_direction=0,
            close_all_positions=Mock(), cancel_order=Mock(), _enter=Mock(return_value=True),
            _clear_brackets=Mock(),
        )
        bar = SimpleNamespace(
            bar_type=bar_type,
            high=SimpleNamespace(as_double=lambda: 101.0),
            low=SimpleNamespace(as_double=lambda: 89.0),
            close=SimpleNamespace(as_double=lambda: 100.0),
        )
        return ComprehensiveMomentumEmaMacdRsiAtrFlip, fake, bar

    def test_stop_exit_retries_and_preserves_brackets_until_flat(self) -> None:
        state = {"long": True, "short": False}
        cls, fake, bar = self._fake(state, {"value": (True, False)})
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        self.assertEqual(fake._stop_price, 90.0)
        fake._clear_brackets.assert_not_called()
        state["long"] = False
        cls.on_bar(fake, bar)
        fake._clear_brackets.assert_called_once()
        fake._enter.assert_not_called()

    def test_reversal_waits_for_real_flat(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock
        state = {"long": False, "short": True}
        signals = {"value": (True, False)}
        cls, fake, bar = self._fake(state, signals)
        fake._stop_price = 110.0
        fake._take_profit_price = 90.0
        bar.low = SimpleNamespace(as_double=lambda: 95.0)
        bar.high = SimpleNamespace(as_double=lambda: 105.0)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        fake._enter.assert_not_called()
        state["short"] = False
        signals["value"] = (False, False)
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once()

    def test_sizing_rejection_waits_for_new_signal_and_exit_continues(self) -> None:
        state = {"long": False, "short": False}
        signals = {"value": (True, False)}
        cls, fake, bar = self._fake(state, signals)
        fake._stop_price = 0.0
        fake._take_profit_price = 0.0
        fake._enter.side_effect = [False, True]
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 0)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 1)
        signals["value"] = (False, False)
        cls.on_bar(fake, bar)
        signals["value"] = (True, False)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
        state["long"] = True
        fake._stop_price = 90.0
        fake._take_profit_price = 110.0
        signals["value"] = (False, False)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()

    def test_snapshot_failure_can_resume_saved_signal(self) -> None:
        state = {"long": False, "short": False}
        signals = {"value": (True, False)}
        cls, fake, bar = self._fake(state, signals)
        fake._stop_price = 0.0
        fake._take_profit_price = 0.0
        fake._enter.side_effect = [RuntimeError("snapshot unavailable"), True]
        with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
            cls.on_bar(fake, bar)
        self.assertEqual((fake._pending_target, fake._sizing_blocked_direction), (1, 0))
        signals["value"] = (False, False)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

    def test_opposite_signal_unlocks_rejected_direction(self) -> None:
        from nautilus_trader.model.enums import OrderSide
        state = {"long": False, "short": False}
        signals = {"value": (True, False)}
        cls, fake, bar = self._fake(state, signals)
        fake._stop_price = 0.0
        fake._take_profit_price = 0.0
        fake._enter.side_effect = [False, True, True]
        for value in ((True, False), (False, True), (True, False)):
            signals["value"] = value
            cls.on_bar(fake, bar)
        self.assertEqual([call.args[0] for call in fake._enter.call_args_list],
                         [OrderSide.BUY, OrderSide.SELL, OrderSide.BUY])

    def test_real_nautilus_stale_opening_states(self) -> None:
        """SUBMITTED/PENDING_UPDATE 可撤；撤销中与终态不重复撤。"""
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
                order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.SELL),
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
        state = {"long": False, "short": False}
        cls, fake, bar = self._fake(state, {"value": (True, False)}, pending=pending)
        cls.on_bar(fake, bar)
        self.assertEqual(fake.cancel_order.call_args_list, [call(submitted), call(updating)])
