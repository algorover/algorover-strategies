import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strategies.connors_percent_b_sma200_long.strategy import ConnorsPercentBSma200Long


class V3SizingTests(unittest.TestCase):
    """已有真实持仓、开仓预留与权益缩水时必须拒绝第二笔。"""

    def test_exposure_snapshot_blocks_opening(self):
        from strategies.connors_percent_b_sma200_long import strategy as module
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
                self.assertIsNone(ConnorsPercentBSma200Long._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')


if __name__ == '__main__':
    unittest.main()

class V3ExitBarTests(unittest.TestCase):
    """退出信号必须撤销未成交开仓并等真实空仓。"""

    def test_exit_cancels_opening_then_retries_close(self):
        from unittest.mock import Mock
        cls = ConnorsPercentBSma200Long
        state = {'long': True}
        opening = SimpleNamespace(is_reduce_only=False, is_pending_cancel=False)
        pending = [opening]
        signals = iter(((False, True), (False, False), (False, False)))
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(), id='test',
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long']),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: pending[:], _exit_pending=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        cls.on_bar(fake, bar)
        fake.cancel_order.assert_called_once_with(opening)
        fake.close_all_positions.assert_not_called()
        pending.clear()
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once_with('BTCUSDT-PERP.BINANCE', reduce_only=True)
        state['long'] = False
        cls.on_bar(fake, bar)
        self.assertFalse(fake._exit_pending)
        fake._enter.assert_not_called()

class V3SizingRefusalTests(unittest.TestCase):
    """持续超卖条件下的确定性拒绝不逐根自动重试。"""

    def test_rearm_requires_signal_gap(self):
        from unittest.mock import Mock
        cls = ConnorsPercentBSma200Long
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signals = iter(((True, False), (True, False), (False, False), (True, False)))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: False),
            _advance=lambda *_args, **_kwargs: next(signals),
            _pending_orders=lambda: [], _exit_pending=False, _sizing_blocked=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        for _ in range(4):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
