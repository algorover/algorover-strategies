import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.cm_multiple_ema_crossover import CmMultipleEmaCrossover
from strategies.cm_multiple_ema_crossover import CmMultipleEmaCrossoverConfig
from strategies.cm_multiple_ema_crossover.strategy import _signals


class SignalTests(unittest.TestCase):
    def test_long_requires_ema21_cross_and_ema13_above_anchor(self):
        self.assertEqual(_signals(54.0, 55.0, 56.0, 56.0, 55.0), (True, False))
        self.assertEqual(_signals(54.0, 55.0, 54.0, 56.0, 55.0), (False, False))

    def test_short_requires_ema21_cross_and_ema13_below_anchor(self):
        self.assertEqual(_signals(56.0, 55.0, 54.0, 54.0, 55.0), (False, True))
        self.assertEqual(_signals(56.0, 55.0, 56.0, 54.0, 55.0), (False, False))

    def test_touch_then_cross_matches_pine_cross_semantics(self):
        self.assertEqual(_signals(55.0, 55.0, 56.0, 56.0, 55.0), (True, False))
        self.assertEqual(_signals(55.0, 55.0, 54.0, 54.0, 55.0), (False, True))


class PackageTests(unittest.TestCase):
    def _strategy(self):
        return CmMultipleEmaCrossover(CmMultipleEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.639589,
        ))

    def test_source_defaults_construct_strategy(self):
        config = CmMultipleEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.639589,
        )
        strategy = CmMultipleEmaCrossover(config)
        self.assertEqual(
            (
                strategy.config.ema8_period,
                strategy.config.ema13_period,
                strategy.config.ema21_period,
                strategy.config.ema55_period,
                strategy.config.order_fraction,
            ),
            (8, 13, 21, 55, 0.639589),
        )

    def test_periods_must_remain_ordered(self):
        config = CmMultipleEmaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.639589,
            ema13_period=60,
        )
        with self.assertRaisesRegex(ValueError, "EMA periods"):
            CmMultipleEmaCrossover(config)

    def test_second_opening_uses_current_equity_and_blocks_filled_or_reserved_exposure(self):
        strategy = self._strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=Quantity.from_str("0.001"),
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        with patch("strategies.cm_multiple_ema_crossover.strategy.sizing_snapshot", return_value=(100000, 0, 0)):
            self.assertEqual(strategy._quantity(63958.9).as_double(), 1.0)
        # 已成交仓位或未成交开仓预留分别占据上限，第二单均被共享风控拒绝。
        for gross, reserved in ((1000000.0, 0.0), (0.0, 1000000.0)):
            with patch("strategies.cm_multiple_ema_crossover.strategy.sizing_snapshot", return_value=(100000, gross, reserved)), \
                 patch("strategies.cm_multiple_ema_crossover.strategy.emit_order_sizing_rejection") as rejected:
                self.assertIsNone(strategy._quantity(63958.9))
            self.assertEqual(rejected.call_args.kwargs["error"].code.value, "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")
        with patch("strategies.cm_multiple_ema_crossover.strategy.sizing_snapshot", return_value=(60000, 60000 * (strategy.config.max_equivalent_leverage or strategy.config.leverage), 0)), \
             patch("strategies.cm_multiple_ema_crossover.strategy.emit_order_sizing_rejection") as rejected:
            self.assertIsNone(strategy._quantity(63958.9))
        self.assertEqual(rejected.call_args.kwargs["error"].code.value, "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_reversal_waits_for_real_flat_and_failed_close_retries(self):
        strategy = self._strategy()
        strategy.instrument = object()
        strategy._pending_reversal = OrderSide.BUY
        state = {"short": True, "pending": False}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_quantity", return_value=Quantity.from_str("1.0")) as qty, \
             patch.object(strategy, "submit_order") as submit, \
             patch.object(type(strategy), "order_factory", new_callable=PropertyMock) as factory:
            factory.return_value.market.return_value = object()
            strategy._reverse_to(OrderSide.BUY, 63958.9)
            strategy._reverse_to(OrderSide.BUY, 63958.9)
            self.assertEqual(close.call_count, 2)  # 拒绝/撤销后旧仓仍在，继续只平旧仓。
            qty.assert_not_called()
            submit.assert_not_called()
            state["short"] = False
            strategy._reverse_to(OrderSide.BUY, 63958.9)
            submit.assert_called_once()
            self.assertIsNone(strategy._pending_reversal)

    def test_pending_opening_cancel_blocks_reversal_until_ack(self):
        strategy = self._strategy()
        order = SimpleNamespace(is_reduce_only=False, is_pending_cancel=False, side=OrderSide.SELL)
        state = {"orders": [order]}
        cache = SimpleNamespace(
            orders_open=lambda **_: state["orders"],
            orders_inflight=lambda **_: [],
        )
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "cancel_order") as cancel:
            self.assertTrue(strategy._has_pending(OrderSide.BUY))
            cancel.assert_called_once_with(order)
            order.is_pending_cancel = True
            self.assertTrue(strategy._has_pending(OrderSide.BUY))
            cancel.assert_called_once()
            state["orders"] = []
            self.assertFalse(strategy._has_pending(OrderSide.BUY))

    def test_first_cross_is_retained_across_async_cancel_and_close(self):
        strategy = self._strategy()
        strategy.instrument = object()
        strategy._previous_21 = 54.0
        strategy._previous_55 = 55.0
        state = {"short": True, "pending": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        bar = SimpleNamespace(bar_type=strategy.signal_bar_type, close=SimpleNamespace(as_double=lambda: 63958.9))
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_update", return_value=(56.0, 56.0, 55.0, True)), \
             patch("strategies.cm_multiple_ema_crossover.strategy._signals", side_effect=[(True, False), (False, False), (False, False)]), \
             patch.object(strategy, "_has_pending", side_effect=lambda _: state["pending"]), \
             patch.object(strategy, "_reverse_to") as reverse:
            strategy.on_bar(bar)
            self.assertEqual(strategy._pending_reversal, OrderSide.BUY)
            reverse.assert_not_called()
            state["pending"] = False
            strategy.on_bar(bar)
            reverse.assert_called_once_with(OrderSide.BUY, 63958.9)
            state["short"] = False
            strategy.on_bar(bar)
            self.assertEqual(reverse.call_count, 2)


if __name__ == "__main__":
    unittest.main()
