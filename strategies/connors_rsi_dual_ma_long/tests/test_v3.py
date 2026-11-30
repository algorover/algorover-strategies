import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strategies.connors_rsi_dual_ma_long.strategy import ConnorsRsiDualMaLong


class V3SizingTests(unittest.TestCase):
    """已有真实持仓、开仓预留与权益缩水时必须拒绝第二笔。"""

    def test_exposure_snapshot_blocks_opening(self):
        from strategies.connors_rsi_dual_ma_long import strategy as module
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
                self.assertIsNone(ConnorsRsiDualMaLong._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')


if __name__ == '__main__':
    unittest.main()

class V3ExitBarTests(unittest.TestCase):
    """已有保护性 reduce-only pending 时保留退出意图直到真实空仓。"""

    def test_exit_intent_waits_for_real_flat(self):
        from unittest.mock import Mock
        cls = ConnorsRsiDualMaLong
        state = {'long': True}
        pending = []
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(), id='test',
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long']),
            _advance=lambda *_args, **_kwargs: True,
            _short_ma=SimpleNamespace(value=90.0),
            _pending_orders=lambda: pending[:], _exit_pending=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(),
        )
        cls.on_bar(fake, bar)
        self.assertTrue(fake._exit_pending)
        fake.close_all_positions.assert_called_once()
        pending.append(SimpleNamespace(is_reduce_only=True))
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        pending.clear()
        state['long'] = False
        cls.on_bar(fake, bar)
        self.assertFalse(fake._exit_pending)
        fake._enter.assert_not_called()

class V3SizingRefusalTests(unittest.TestCase):
    """RSI 入场条件未重置时不自动重复确定性 sizing 失败。"""

    def test_rearm_requires_condition_gap(self):
        from unittest.mock import Mock
        cls = ConnorsRsiDualMaLong
        bar_type = object()
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        rsi = SimpleNamespace(value=2.0)
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                rsi_entry_max=10.0, use_rsi_ma_filter=False),
            portfolio=SimpleNamespace(is_net_long=lambda _: False),
            _advance=lambda *_args, **_kwargs: True,
            _rsi=rsi, _long_ma=SimpleNamespace(value=90.0),
            _short_ma=SimpleNamespace(value=90.0),
            _pending_orders=lambda: [], _exit_pending=False, _sizing_blocked=False,
            cancel_order=Mock(), close_all_positions=Mock(), _enter=Mock(return_value=False),
        )
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 1)
        rsi.value = 50.0
        cls.on_bar(fake, bar)
        rsi.value = 2.0
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
