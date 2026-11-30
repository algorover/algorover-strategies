import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.comprehensive_candlestick_pattern_flip import (
    ComprehensiveCandlestickPatternFlip,
    ComprehensiveCandlestickPatternFlipConfig,
)
from strategies.comprehensive_candlestick_pattern_flip.patterns import OhlcBar, detect_trade_direction


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = ComprehensiveCandlestickPatternFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = ComprehensiveCandlestickPatternFlip(self.config)

    def test_bullish_engulfing_detected(self) -> None:
        bars = [
            OhlcBar(102.0, 103.0, 100.0, 100.5),
            OhlcBar(101.0, 101.5, 99.0, 99.5),
            OhlcBar(100.0, 100.5, 98.0, 98.5),
            OhlcBar(99.0, 99.5, 97.0, 97.5),
            OhlcBar(97.0, 105.0, 96.0, 104.0),
        ]
        direction = detect_trade_direction(
            bars,
            body_avg=2.5,
            up_trend=False,
            down_trend=True,
            prev_up_trend=False,
        )
        self.assertEqual(direction, "bullish")

    def test_advance_numeric_path(self) -> None:
        seq = [
            (100.0, 102.0, 98.0, 99.0),
            (99.0, 101.0, 97.0, 98.0),
            (98.0, 100.0, 96.0, 97.0),
            (97.0, 99.0, 95.0, 96.0),
            (96.0, 104.0, 95.0, 103.0),
            (103.0, 106.0, 102.0, 105.0),
        ]
        for idx, ohlc in enumerate(seq):
            o, h, l, c = ohlc
            result = self.strategy._advance(bar=_bar(self.bar_type, o, h, l, c, idx + 1), trade=False)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.comprehensive_candlestick_pattern_flip.strategy")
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
        from strategies.comprehensive_candlestick_pattern_flip import strategy as module
        fake = SimpleNamespace(instrument=object())
        with patch.object(module, "sizing_snapshot", side_effect=RuntimeError("snapshot unavailable")), \
             patch.object(module, "emit_order_sizing_rejection") as rejected:
            with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
                module.ComprehensiveCandlestickPatternFlip._qty(fake, 100.0)
            rejected.assert_not_called()


class V3OrderFlowTests(unittest.TestCase):
    """反手和保护性平仓按真实仓位推进。"""

    def _fake(self, state, directions, *, close=100.0, open_px=100.0):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from strategies.comprehensive_candlestick_pattern_flip.strategy import ComprehensiveCandlestickPatternFlip
        bar_type = object()
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE", stop_loss_pct=0.015),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            _advance=lambda *_args, **_kwargs: next(directions),
            _pending_orders=lambda: [], _pending_target=0,
            _sizing_blocked_direction=0,
            _exit_requested=False, _entry_price=100.0,
            close_all_positions=Mock(), cancel_order=Mock(), _enter=Mock(return_value=True),
        )
        fake._rebalance = lambda desired, price: ComprehensiveCandlestickPatternFlip._rebalance(fake, desired, price)
        bar = SimpleNamespace(
            bar_type=bar_type,
            open=SimpleNamespace(as_double=lambda: open_px),
            close=SimpleNamespace(as_double=lambda: close),
        )
        return ComprehensiveCandlestickPatternFlip, fake, bar

    def test_single_reversal_signal_retries_close_then_enters_after_flat(self) -> None:
        state = {"long": False, "short": True}
        cls, fake, bar = self._fake(state, iter(("bullish", None, None)))
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        fake._enter.assert_not_called()
        state["short"] = False
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once()

    def test_stop_exit_preserves_reference_until_flat_and_does_not_reopen(self) -> None:
        state = {"long": True, "short": False}
        cls, fake, bar = self._fake(state, iter((None, None, None)), close=95.0)
        fake._pending_target = 1
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 0)
        cls.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        self.assertEqual(fake._entry_price, 100.0)
        state["long"] = False
        cls.on_bar(fake, bar)
        self.assertIsNone(fake._entry_price)
        fake._enter.assert_not_called()

    def test_sizing_rejection_waits_for_new_pattern_and_exit_continues(self) -> None:
        state = {"long": False, "short": False}
        cls, fake, bar = self._fake(state, iter(("bullish", "bullish", None, "bullish")))
        fake._enter.side_effect = [False, True]
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 0)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 1)
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
        state["long"] = True
        fake._entry_price = 100.0
        fake._advance = lambda **_kwargs: None
        bar.close.as_double = lambda: 95.0
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()

    def test_snapshot_failure_can_resume_saved_pattern(self) -> None:
        state = {"long": False, "short": False}
        cls, fake, bar = self._fake(state, iter(("bullish", None)))
        fake._enter.side_effect = [RuntimeError("snapshot unavailable"), True]
        with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
            cls.on_bar(fake, bar)
        self.assertEqual((fake._pending_target, fake._sizing_blocked_direction), (1, 0))
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

    def test_opposite_pattern_unlocks_rejected_direction(self) -> None:
        from nautilus_trader.model.enums import OrderSide
        state = {"long": False, "short": False}
        cls, fake, bar = self._fake(state, iter(("bullish", "bearish", "bullish")))
        fake._enter.side_effect = [False, True, True]
        for _ in range(3):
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
        cls, fake, _bar = self._fake(state, iter(()))
        fake._pending_orders = lambda: pending
        cls._rebalance(fake, 1, 100.0)
        self.assertEqual(fake.cancel_order.call_args_list, [call(submitted), call(updating)])
