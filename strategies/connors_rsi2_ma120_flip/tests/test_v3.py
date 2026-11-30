import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strategies.connors_rsi2_ma120_flip.strategy import ConnorsRsi2Ma120Flip


class V3SizingTests(unittest.TestCase):
    """已有真实持仓、开仓预留与权益缩水时必须拒绝第二笔。"""

    def test_exposure_snapshot_blocks_opening(self):
        from strategies.connors_rsi2_ma120_flip import strategy as module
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
                self.assertIsNone(ConnorsRsi2Ma120Flip._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')


if __name__ == '__main__':
    unittest.main()

class V3ContinuousBarTests(unittest.TestCase):
    """反手 reduce-only 平仓未完成时，后来的单根目标必须保留。"""

    def test_latest_target_waits_for_real_flat(self):
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        cls = ConnorsRsi2Ma120Flip
        state = {'long': True, 'short': False}
        pending = []
        signals = iter(((False, True, False, False),
                        (True, False, False, False),
                        (False, False, False, False)))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long'],
                                      is_net_short=lambda _: state['short']),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: pending[:], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once_with('BTCUSDT-PERP.BINANCE', reduce_only=True)
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 1)
        fake._enter.assert_not_called()
        pending.clear()
        state['long'] = False
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once_with(OrderSide.BUY, 100.0)

    def test_conflicting_submitted_opening_is_canceled(self):
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        cls = ConnorsRsi2Ma120Flip
        opening = SimpleNamespace(is_reduce_only=False, side=OrderSide.SELL,
                                  is_pending_cancel=False)
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: False,
                                      is_net_short=lambda _: False),
            _pending_orders=lambda: [opening], _pending_target=1, _sizing_blocked_target=0,
            _reversal_closing=False, cancel_order=Mock(),
            close_all_positions=Mock(), _enter=Mock(),
        )
        cls._rebalance(fake, 1, 100.0)
        fake.cancel_order.assert_called_once_with(opening)
        fake._enter.assert_not_called()


class V3ReversalCancellationTests(unittest.TestCase):
    """最新目标回到当前持仓方向时撤销无谓的反手平仓。"""

    def test_reversal_close_canceled_when_target_returns(self):
        from unittest.mock import Mock
        from strategies.connors_rsi2_ma120_flip.strategy import ConnorsRsi2Ma120Flip
        order = SimpleNamespace(is_reduce_only=True, is_pending_cancel=False)
        pending = [order]
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False),
            _pending_orders=lambda: pending[:], _pending_target=1,
            _sizing_blocked_target=0, _reversal_closing=True,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        ConnorsRsi2Ma120Flip._rebalance(fake, 1, 100.0)
        fake.cancel_order.assert_called_once_with(order)
        self.assertEqual(fake._pending_target, 1)
        pending.clear()
        ConnorsRsi2Ma120Flip._rebalance(fake, 1, 100.0)
        self.assertEqual(fake._pending_target, 0)
        fake._enter.assert_not_called()

class V3SizingRefusalTests(unittest.TestCase):
    """同一持续信号的确定性 sizing 拒绝不能每根 bar 重算。"""

    def test_same_signal_does_not_retry_until_signal_resets(self):
        from unittest.mock import Mock
        cls = ConnorsRsi2Ma120Flip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signals = iter(((True, False, False, False),
                        (True, False, False, False),
                        (False, False, False, False),
                        (True, False, False, False)))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        for _ in range(4):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
        self.assertEqual(fake._sizing_blocked_target, 1)

class V3DirectSignalSwitchTests(unittest.TestCase):
    """BUY→SELL→BUY 都是新输入，无空白 bar 也需解除旧方向阻塞。"""

    def test_opposite_signal_rearms_prior_side(self):
        from unittest.mock import Mock
        cls = ConnorsRsi2Ma120Flip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signals = iter(((True, False, False, False),
                        (False, True, False, False),
                        (True, False, False, False)))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        for _ in range(3):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 3)
