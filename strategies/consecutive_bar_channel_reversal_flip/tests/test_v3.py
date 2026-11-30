import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strategies.consecutive_bar_channel_reversal_flip.strategy import ConsecutiveBarChannelReversalFlip


class V3SizingTests(unittest.TestCase):
    """已有真实持仓、开仓预留与权益缩水时必须拒绝第二笔。"""

    def test_exposure_snapshot_blocks_opening(self):
        from strategies.consecutive_bar_channel_reversal_flip import strategy as module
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
                self.assertIsNone(ConsecutiveBarChannelReversalFlip._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')


if __name__ == '__main__':
    unittest.main()

class V3ContinuousBarTests(unittest.TestCase):
    """三角反转信号只发生一根，也要等待平仓事件。"""

    def test_one_bar_target_waits_for_reversal_fill(self):
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        cls = ConsecutiveBarChannelReversalFlip
        state = {'long': True}
        pending = []
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long'],
                                      is_net_short=lambda _: False),
            _pending_target=0, _sizing_blocked_target=0, _reversal_closing=False,
            _pending_orders=lambda: pending[:], cancel_order=Mock(),
            close_all_positions=Mock(), _enter=Mock(),
        )
        seen = {'bars': 0}
        def advance(*_args, **_kwargs):
            seen['bars'] += 1
            if seen['bars'] == 1:
                fake._pending_target = -1
        fake._advance = advance
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, -1)
        pending.clear()
        state['long'] = False
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once_with(OrderSide.SELL, 100.0)


class V3ReversalCancellationTests(unittest.TestCase):
    """最新目标回到当前持仓方向时撤销无谓的反手平仓。"""

    def test_reversal_close_canceled_when_target_returns(self):
        from unittest.mock import Mock
        from strategies.consecutive_bar_channel_reversal_flip.strategy import ConsecutiveBarChannelReversalFlip
        order = SimpleNamespace(is_reduce_only=True, is_pending_cancel=False)
        pending = [order]
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False),
            _pending_orders=lambda: pending[:], _pending_target=1,
            _sizing_blocked_target=0, _reversal_closing=True,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        ConsecutiveBarChannelReversalFlip._rebalance(fake, 1, 100.0)
        fake.cancel_order.assert_called_once_with(order)
        self.assertEqual(fake._pending_target, 1)
        pending.clear()
        ConsecutiveBarChannelReversalFlip._rebalance(fake, 1, 100.0)
        self.assertEqual(fake._pending_target, 0)
        fake._enter.assert_not_called()

class V3SizingRefusalTests(unittest.TestCase):
    """三角信号失败后只允许新的三角事件再次触发 sizing。"""

    def test_one_bar_refusal_does_not_repeat(self):
        from unittest.mock import Mock
        cls = ConsecutiveBarChannelReversalFlip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _reversal_closing=False, cancel_order=Mock(), close_all_positions=Mock(),
            _enter=Mock(return_value=False),
        )
        count = {'bars': 0}
        def advance(*_args, **_kwargs):
            count['bars'] += 1
            if count['bars'] in (1, 3):
                fake._sizing_blocked_target = 0
                fake._pending_target = 1
        fake._advance = advance
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        for _ in range(3):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

class V3DirectSignalSwitchTests(unittest.TestCase):
    """三角方向直接交替也必须重置旧 sizing 拒绝锁。"""

    def test_buy_sell_buy_events(self):
        from unittest.mock import Mock
        cls = ConsecutiveBarChannelReversalFlip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _reversal_closing=False, cancel_order=Mock(), close_all_positions=Mock(),
            _enter=Mock(return_value=False),
        )
        targets = iter((1, -1, 1))
        def advance(*_args, **_kwargs):
            fake._sizing_blocked_target = 0
            fake._pending_target = next(targets)
        fake._advance = advance
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        for _ in range(3):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 3)
