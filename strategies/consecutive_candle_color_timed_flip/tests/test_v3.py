import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strategies.consecutive_candle_color_timed_flip.strategy import ConsecutiveCandleColorTimedFlip


class V3SizingTests(unittest.TestCase):
    """已有真实持仓、开仓预留与权益缩水时必须拒绝第二笔。"""

    def test_exposure_snapshot_blocks_opening(self):
        from strategies.consecutive_candle_color_timed_flip import strategy as module
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000.0, leverage=1.0,
                order_fraction=0.30, max_total_exposure_fraction=0.30,
                max_equivalent_leverage=1.0, instrument_id='BTCUSDT-PERP.BINANCE'),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                min_notional=None, make_qty=lambda raw, **_: SimpleNamespace(as_double=lambda: raw)),
        )
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0),
                                        (50000.0, 50000.0, 0.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, 'sizing_snapshot', return_value=(equity, gross, reserved)), \
                 patch.object(module, 'emit_order_sizing_rejection') as rejected:
                self.assertIsNone(ConsecutiveCandleColorTimedFlip._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')


if __name__ == '__main__':
    unittest.main()

class V3ContinuousBarTests(unittest.TestCase):
    """限时退出从真实持仓开始计数，反手等待 reduce-only 完成。"""

    def test_timed_exit_waits_for_fill_and_retries_after_rejected_close(self):
        from unittest.mock import Mock

        cls = ConsecutiveCandleColorTimedFlip
        instrument_id = 'BTCUSDT-PERP.BINANCE'
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        position = {'long': True}
        pending = []
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id=instrument_id, num_candles_to_exit=2),
            portfolio=SimpleNamespace(is_net_long=lambda _: position['long'],
                                      is_net_short=lambda _: False),
            _advance=Mock(return_value={'enter_long': True, 'enter_short': False}),
            _pending_orders=lambda: pending[:], _pending_target=1, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            _tracked_side=1, _bars_since_entry=1,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)

        # 持仓第 2 根实时 bar 触发限时退出，不能被持续开仓信号覆盖。
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once_with(instrument_id, reduce_only=True)
        self.assertTrue(fake._exit_pending)
        self.assertEqual(fake._pending_target, 0)
        fake._enter.assert_not_called()

        # reduce-only 平仓单在途时不重复发单；拒绝或撤销后仓位仍在，下一根 bar 重试。
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        cls.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 1)
        pending.clear()
        cls.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        fake.cancel_order.assert_not_called()
        fake._enter.assert_not_called()

        # 真实空仓后清除退出意图，不在同一根 bar 因旧信号立即重开。
        position['long'] = False
        cls.on_bar(fake, bar)
        self.assertFalse(fake._exit_pending)
        self.assertEqual(fake._bars_since_entry, 0)
        fake._enter.assert_not_called()

    def test_latest_opposite_target_waits_for_flat(self):
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        cls = ConsecutiveCandleColorTimedFlip
        state = {'long': True}
        pending = []
        signals = iter(({'enter_long': False, 'enter_short': True},
                        {'enter_long': True, 'enter_short': False},
                        {'enter_long': False, 'enter_short': False}))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE', num_candles_to_exit=10),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long'],
                                      is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: pending[:], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            _tracked_side=0, _bars_since_entry=0,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 1)
        pending.clear()
        state['long'] = False
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once_with(OrderSide.BUY, 100.0)


class V3ReversalCancellationTests(unittest.TestCase):
    """最新目标回到当前持仓方向时撤销无谓的反手平仓。"""

    def test_reversal_close_canceled_when_target_returns(self):
        from unittest.mock import Mock
        from strategies.consecutive_candle_color_timed_flip.strategy import ConsecutiveCandleColorTimedFlip
        order = SimpleNamespace(is_reduce_only=True, is_pending_cancel=False)
        pending = [order]
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False),
            _pending_orders=lambda: pending[:], _pending_target=1,
            _sizing_blocked_target=0, _reversal_closing=True,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        ConsecutiveCandleColorTimedFlip._rebalance(fake, 1, 100.0)
        fake.cancel_order.assert_called_once_with(order)
        self.assertEqual(fake._pending_target, 1)
        pending.clear()
        ConsecutiveCandleColorTimedFlip._rebalance(fake, 1, 100.0)
        self.assertEqual(fake._pending_target, 0)
        fake._enter.assert_not_called()

class V3SizingRefusalTests(unittest.TestCase):
    """连续同色条件保持为真时不自动重试确定性拒绝。"""

    def test_rearm_requires_signal_gap(self):
        from unittest.mock import Mock
        cls = ConsecutiveCandleColorTimedFlip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signals = iter(({'enter_long': True, 'enter_short': False},
                        {'enter_long': True, 'enter_short': False},
                        {'enter_long': False, 'enter_short': False},
                        {'enter_long': True, 'enter_short': False}))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE', num_candles_to_exit=10),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            _tracked_side=0, _bars_since_entry=0,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        for _ in range(4):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

class V3DirectSignalSwitchTests(unittest.TestCase):
    """红绿条件直接交替时，不能保留旧方向的 sizing 拒绝锁。"""

    def test_long_short_long_without_neutral_bar(self):
        from unittest.mock import Mock
        cls = ConsecutiveCandleColorTimedFlip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signals = iter(({'enter_long': True, 'enter_short': False},
                        {'enter_long': False, 'enter_short': True},
                        {'enter_long': True, 'enter_short': False}))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE', num_candles_to_exit=10),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            _tracked_side=0, _bars_since_entry=0,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        for _ in range(3):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 3)
