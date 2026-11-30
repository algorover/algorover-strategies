import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strategies.connors_rsi2_sma200_reversal_flip.strategy import ConnorsRsi2Sma200ReversalFlip


class V3SizingTests(unittest.TestCase):
    """已有真实持仓、开仓预留与权益缩水时必须拒绝第二笔。"""

    def test_exposure_snapshot_blocks_opening(self):
        from strategies.connors_rsi2_sma200_reversal_flip import strategy as module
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
                self.assertIsNone(ConnorsRsi2Sma200ReversalFlip._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')


if __name__ == '__main__':
    unittest.main()

class V3ContinuousBarTests(unittest.TestCase):
    """原 Pine 比较式保留，反手仍等待旧仓真实平掉。"""

    def test_latest_signal_survives_reduce_only_pending(self):
        from unittest.mock import Mock
        from nautilus_trader.model.enums import OrderSide
        cls = ConnorsRsi2Sma200ReversalFlip
        state = {'short': True}
        pending = []
        rsi = SimpleNamespace(value=2.0)
        trend = SimpleNamespace(value=100.0)
        exit_ma = SimpleNamespace(value=100.0)
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 200.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                                   oversold=5.0, overbought=95.0, stop_loss_pct=3.0),
            portfolio=SimpleNamespace(is_net_long=lambda _: False,
                                      is_net_short=lambda _: state['short']),
            _advance=lambda *_args, **_kwargs: True,
            _rsi=rsi, _trend_ma=trend, _exit_ma=exit_ma,
            _avg_entry=lambda: 100.0, _pending_orders=lambda: pending[:],
            _pending_target=0, _sizing_blocked_target=0, _exit_pending=False, _reversal_closing=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        rsi.value = 98.0
        trend.value = 300.0
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, -1)
        pending.clear()
        state['short'] = False
        rsi.value = 50.0
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once_with(OrderSide.SELL, 200.0)


class V3ReversalCancellationTests(unittest.TestCase):
    """最新目标回到当前持仓方向时撤销无谓的反手平仓。"""

    def test_reversal_close_canceled_when_target_returns(self):
        from unittest.mock import Mock
        from strategies.connors_rsi2_sma200_reversal_flip.strategy import ConnorsRsi2Sma200ReversalFlip
        order = SimpleNamespace(is_reduce_only=True, is_pending_cancel=False)
        pending = [order]
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False),
            _pending_orders=lambda: pending[:], _pending_target=1,
            _sizing_blocked_target=0, _reversal_closing=True,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        ConnorsRsi2Sma200ReversalFlip._rebalance(fake, 1, 100.0)
        fake.cancel_order.assert_called_once_with(order)
        self.assertEqual(fake._pending_target, 1)
        pending.clear()
        ConnorsRsi2Sma200ReversalFlip._rebalance(fake, 1, 100.0)
        self.assertEqual(fake._pending_target, 0)
        fake._enter.assert_not_called()

class V3SizingRefusalTests(unittest.TestCase):
    """同一 RSI 事件的确定性 sizing 拒绝只报告一次。"""

    def test_same_condition_does_not_retry_until_gap(self):
        from unittest.mock import Mock
        cls = ConnorsRsi2Sma200ReversalFlip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 200.0))
        rsi = SimpleNamespace(value=2.0)
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                                   oversold=5.0, overbought=95.0, stop_loss_pct=3.0),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: True,
            _rsi=rsi, _trend_ma=SimpleNamespace(value=100.0),
            _exit_ma=SimpleNamespace(value=100.0), _avg_entry=lambda: None,
            _pending_orders=lambda: [], _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 1)
        rsi.value = 50.0
        cls.on_bar(fake, bar)
        rsi.value = 2.0
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

class V3DirectSignalSwitchTests(unittest.TestCase):
    """RSI 买卖直接交替时，应按每次新方向重新评估。"""

    def test_buy_sell_buy_without_neutral(self):
        from unittest.mock import Mock
        cls = ConnorsRsi2Sma200ReversalFlip
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 200.0))
        rsi = SimpleNamespace(value=2.0)
        trend = SimpleNamespace(value=100.0)
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                                   oversold=5.0, overbought=95.0, stop_loss_pct=3.0),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            _advance=lambda *_args, **_kwargs: True,
            _rsi=rsi, _trend_ma=trend, _exit_ma=SimpleNamespace(value=100.0),
            _avg_entry=lambda: None, _pending_orders=lambda: [],
            _pending_target=0, _sizing_blocked_target=0,
            _exit_pending=False, _reversal_closing=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        fake._rebalance = lambda desired, price: cls._rebalance(fake, desired, price)
        cls.on_bar(fake, bar)
        rsi.value, trend.value = 98.0, 300.0
        cls.on_bar(fake, bar)
        rsi.value, trend.value = 2.0, 100.0
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 3)
