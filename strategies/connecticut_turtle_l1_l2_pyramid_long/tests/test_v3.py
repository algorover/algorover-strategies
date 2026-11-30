import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from strategies.connecticut_turtle_l1_l2_pyramid_long.strategy import ConnecticutTurtleL1L2PyramidLong as Turtle
from strategies.connecticut_turtle_l1_l2_pyramid_long.strategy import ConnecticutTurtleL1L2PyramidLongConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId


class TurtleV3Tests(unittest.TestCase):
    """提交不占用已成交腿数，成交变化才推进金字塔和保护价。"""

    def test_pyramid_fill_confirmation_and_canceled_order(self):
        state = {'qty': 1.0}
        pending = []
        fake = SimpleNamespace(
            config=SimpleNamespace(pyramid_leg_fraction=0.06),
            _pending_add=None, _pending_initial=False, _total_buys=1,
            _last_position_qty=1.0, _submit=Mock(), _record_pyramid=Mock(),
            _position_qty=lambda: state['qty'], _pending_orders=lambda: pending[:],
        )
        Turtle._pyramid_buy(fake, 100.0, 102.0, 2.0)
        self.assertEqual(fake._total_buys, 1)
        self.assertIsNotNone(fake._pending_add)
        pending.append(SimpleNamespace(is_reduce_only=False))
        Turtle._sync_fills(fake)
        self.assertEqual(fake._total_buys, 1)
        self.assertIsNotNone(fake._pending_add)
        # 部分成交且 remainder 未终态时不推进最终腿数/保护价。
        state['qty'] = 1.5
        Turtle._sync_fills(fake)
        fake._record_pyramid.assert_not_called()
        self.assertIsNotNone(fake._pending_add)
        pending.clear()
        Turtle._sync_fills(fake)
        fake._record_pyramid.assert_called_once_with(100.0, 102.0, 2.0)
        self.assertIsNone(fake._pending_add)

    def test_public_base_fraction_bounds_private_add_on_multiplier(self):
        config = ConnecticutTurtleL1L2PyramidLongConfig(
            instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),
            bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'),
            order_fraction=0.03,
        )
        with self.assertRaisesRegex(ValueError, 'pyramid leg fraction'):
            Turtle(config)

    def test_existing_gross_or_reserved_rejects_last_leg(self):
        from strategies.connecticut_turtle_l1_l2_pyramid_long import strategy as module
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000.0, leverage=1.0,
                order_fraction=0.30, pyramid_leg_fraction=0.06,
                max_total_exposure_fraction=0.60, max_equivalent_leverage=1.0,
                instrument_id='BTCUSDT-PERP.BINANCE'),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                make_qty=lambda raw, **_: SimpleNamespace(as_double=lambda: raw)),
        )
        for gross, reserved in ((100000.0, 0.0), (95000.0, 5000.0)):
            with self.subTest(gross=gross, reserved=reserved), \
                 patch.object(module, 'sizing_snapshot', return_value=(100000.0, gross, reserved)), \
                 patch.object(module, 'emit_order_sizing_rejection') as rejected:
                self.assertIsNone(Turtle._qty(fake, 100.0, 0.06))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')
        with patch.object(module, 'sizing_snapshot', return_value=(100000.0, 54000.0, 0.0)), \
             patch.object(module, 'emit_order_sizing_approved') as approved:
            self.assertIsNotNone(Turtle._qty(fake, 100.0, 0.06))
            approved.assert_called_once()

    def test_exit_intent_stays_until_actual_flat(self):
        state = {'long': True}
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            _pending_orders=lambda: [], portfolio=SimpleNamespace(is_net_long=lambda _: state['long']),
            close_all_positions=Mock(), cancel_order=Mock(), _clear_buy=Mock(),
            _exit_win=False, _exit_pending=True, _restart_l2=None,
        )
        Turtle._finish_exit(fake)
        self.assertTrue(fake._exit_pending)
        fake.close_all_positions.assert_called_once()
        state['long'] = False
        Turtle._finish_exit(fake)
        self.assertFalse(fake._exit_pending)
        fake._clear_buy.assert_called_once_with(win=False)

    def test_live_atr_stop_crossing_retries_reduce_only_until_flat(self):
        instrument_id = 'BTCUSDT-PERP.BINANCE'
        bar_type = object()
        bar = SimpleNamespace(
            bar_type=bar_type,
            high=SimpleNamespace(as_double=lambda: 95.0),
            close=SimpleNamespace(as_double=lambda: 94.0),
        )
        state = {'long': True}
        pending = []
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(), id='test',
            config=SimpleNamespace(instrument_id=instrument_id),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long']),
            _advance=lambda *_args, **_kwargs: {
                'atr': 2.0, 'l1_long_prev': 120.0, 'l2_long_prev': 120.0,
                'l1_exit_prev': 80.0, 'l2_exit_prev': 70.0,
            },
            _sync_fills=Mock(), _pending_orders=lambda: pending[:],
            _in_buy=True, _pending_initial=False, _exit_pending=False,
            _exit_win=False, _restart_l2=None, _vol_stop_price=95.0,
            close_all_positions=Mock(), cancel_order=Mock(), _clear_buy=Mock(),
        )
        fake._finish_exit = lambda: Turtle._finish_exit(fake)

        # 实时 bar 跌破已成交腿的 ATR 保护价，直接发 reduce-only 平仓。
        Turtle.on_bar(fake, bar)
        self.assertTrue(fake._exit_pending)
        fake.close_all_positions.assert_called_once_with(instrument_id, reduce_only=True)

        # 平仓单在途不重复提交；拒绝或撤销后仓位仍在，下一根继续保护。
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        Turtle.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 1)
        pending.clear()
        Turtle.on_bar(fake, bar)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        fake.cancel_order.assert_not_called()

        state['long'] = False
        Turtle.on_bar(fake, bar)
        self.assertFalse(fake._exit_pending)
        fake._clear_buy.assert_called_once_with(win=False)


if __name__ == '__main__':
    unittest.main()

class TurtleContinuousBarTests(unittest.TestCase):
    """真实 on_bar 连续推进时，未成交开仓不会被当成第一腿。"""

    def test_initial_leg_counts_only_after_real_position(self):
        state = {'qty': 0.0}
        pending = []
        bar_type = object()
        bar = SimpleNamespace(
            bar_type=bar_type,
            high=SimpleNamespace(as_double=lambda: 120.0),
            close=SimpleNamespace(as_double=lambda: 110.0),
        )
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(), id='test',
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                stop_atr_multiplier=2.0, pyramid_atr_multiplier=1.0,
                max_total_buys=6, order_fraction=0.3),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['qty'] > 0),
            _advance=lambda *_args, **_kwargs: {
                'atr': 2.0, 'l2_long_prev': 100.0, 'l1_long_prev': 100.0,
                'l1_exit_prev': 90.0, 'l2_exit_prev': 80.0,
            },
            _pending_orders=lambda: pending[:], _position_qty=lambda: state['qty'],
            _submit=Mock(), _clear_buy=Mock(), close_all_positions=Mock(),
            _in_buy=False, _win=False, _mode='', _pending_initial=False,
            _pending_add=None, _last_position_qty=0.0, _total_buys=0,
            _blocked_entry=False, _blocked_add=False,
            _exit_pending=False, _exit_win=False, _restart_l2=None,
        )
        fake._sync_fills = lambda: Turtle._sync_fills(fake)
        fake._start_buy = lambda *args: Turtle._start_buy(fake, *args)
        Turtle.on_bar(fake, bar)
        self.assertTrue(fake._pending_initial)
        self.assertEqual(fake._total_buys, 0)
        pending.append(SimpleNamespace(is_reduce_only=False))
        Turtle.on_bar(fake, bar)
        self.assertEqual(fake._total_buys, 0)
        state['qty'] = 0.5
        Turtle.on_bar(fake, bar)
        self.assertEqual(fake._total_buys, 0)
        pending.clear()
        state['qty'] = 1.0
        Turtle.on_bar(fake, bar)
        self.assertFalse(fake._pending_initial)
        self.assertEqual(fake._total_buys, 1)
        self.assertEqual(fake._submit.call_count, 1)

class TurtleSizingRefusalTests(unittest.TestCase):
    """确定性 sizing 拒绝后，旧突破条件不能逐根自动重试。"""

    def test_rearm_initial_entry_only_after_breakout_gap(self):
        state = {'close': 110.0}
        bar_type = object()
        bar = SimpleNamespace(
            bar_type=bar_type,
            high=SimpleNamespace(as_double=lambda: 120.0),
            close=SimpleNamespace(as_double=lambda: state['close']),
        )
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(), id='test',
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                stop_atr_multiplier=2.0, pyramid_atr_multiplier=1.0,
                max_total_buys=6, order_fraction=0.3),
            portfolio=SimpleNamespace(is_net_long=lambda _: False),
            _advance=lambda *_args, **_kwargs: {
                'atr': 2.0, 'l2_long_prev': 100.0, 'l1_long_prev': 100.0,
                'l1_exit_prev': 90.0, 'l2_exit_prev': 80.0,
            },
            _pending_orders=lambda: [], _position_qty=lambda: 0.0,
            _submit=Mock(return_value=False), close_all_positions=Mock(),
            _in_buy=False, _win=False, _mode='', _pending_initial=False,
            _pending_add=None, _last_position_qty=0.0, _total_buys=0,
            _exit_pending=False, _exit_win=False, _restart_l2=None,
            _blocked_entry=False, _blocked_add=False,
        )
        fake._sync_fills = lambda: Turtle._sync_fills(fake)
        fake._start_buy = lambda *args: Turtle._start_buy(fake, *args)
        fake._clear_buy = lambda **kwargs: Turtle._clear_buy(fake, **kwargs)
        Turtle.on_bar(fake, bar)
        Turtle.on_bar(fake, bar)
        self.assertEqual(fake._submit.call_count, 1)
        state['close'] = 90.0
        Turtle.on_bar(fake, bar)
        state['close'] = 110.0
        Turtle.on_bar(fake, bar)
        self.assertEqual(fake._submit.call_count, 2)

    def test_zero_fill_add_reject_or_cancel_does_not_retry_each_bar(self):
        for terminal in ('rejected', 'canceled'):
            with self.subTest(terminal=terminal):
                state = {'close': 110.0}
                pending = [SimpleNamespace(is_reduce_only=False)]
                bar_type = object()
                bar = SimpleNamespace(
                    bar_type=bar_type,
                    high=SimpleNamespace(as_double=lambda: 110.0),
                    close=SimpleNamespace(as_double=lambda: state['close']),
                )
                fake = SimpleNamespace(
                    signal_bar_type=bar_type, instrument=object(), id='test',
                    config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                        max_total_buys=6, pyramid_leg_fraction=0.06),
                    portfolio=SimpleNamespace(is_net_long=lambda _: True),
                    _advance=lambda *_args, **_kwargs: {
                        'atr': 2.0, 'l2_long_prev': 120.0, 'l1_long_prev': 120.0,
                        'l1_exit_prev': 80.0, 'l2_exit_prev': 70.0,
                    },
                    _pending_orders=lambda: pending[:], _position_qty=lambda: 1.0,
                    _submit=Mock(return_value=True), _record_pyramid=Mock(),
                    _in_buy=True, _win=False, _mode='L1', _pending_initial=False,
                    _pending_add=(0.06, 110.0, 110.0, 2.0, 1.0),
                    _last_position_qty=1.0, _total_buys=1,
                    _vol_stop_price=80.0, _next_buy_price=105.0,
                    _avg_price=100.0, _blocked_entry=False, _blocked_add=False,
                    _exit_pending=False, _exit_win=False, _restart_l2=None,
                )
                fake._sync_fills = lambda: Turtle._sync_fills(fake)
                fake._pyramid_buy = lambda *args: Turtle._pyramid_buy(fake, *args)
                Turtle.on_bar(fake, bar)
                self.assertIsNotNone(fake._pending_add)
                # venue 拒单/撤单均表现为零成交、无未完成委托。
                pending.clear()
                Turtle.on_bar(fake, bar)
                Turtle.on_bar(fake, bar)
                self.assertIsNone(fake._pending_add)
                self.assertTrue(fake._blocked_add)
                fake._submit.assert_not_called()
                fake._record_pyramid.assert_not_called()
                state['close'] = 104.0
                Turtle.on_bar(fake, bar)
                state['close'] = 110.0
                Turtle.on_bar(fake, bar)
                fake._submit.assert_called_once()

    def test_snapshot_failure_before_add_submit_retries_same_breakout_after_recovery(self):
        from strategies.connecticut_turtle_l1_l2_pyramid_long import strategy as module
        pending = []
        bar_type = object()
        bar = SimpleNamespace(
            bar_type=bar_type,
            high=SimpleNamespace(as_double=lambda: 110.0),
            close=SimpleNamespace(as_double=lambda: 110.0),
        )
        fake = SimpleNamespace(
            signal_bar_type=bar_type, id='test',
            instrument=SimpleNamespace(
                multiplier=1.0, min_quantity=None, min_notional=None,
                make_qty=lambda raw, **_: SimpleNamespace(as_double=lambda: raw),
            ),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE',
                max_total_buys=6, pyramid_leg_fraction=0.06,
                initial_capital=100000.0, leverage=1.0, order_fraction=0.30,
                max_total_exposure_fraction=0.60, max_equivalent_leverage=1.0),
            portfolio=SimpleNamespace(is_net_long=lambda _: True),
            _advance=lambda *_args, **_kwargs: {
                'atr': 2.0, 'l2_long_prev': 120.0, 'l1_long_prev': 120.0,
                'l1_exit_prev': 80.0, 'l2_exit_prev': 70.0,
            },
            _pending_orders=lambda: pending[:], _position_qty=lambda: 1.0,
            order_factory=SimpleNamespace(market=Mock(return_value=object())),
            submit_order=Mock(),
            _in_buy=True, _win=False, _mode='L1', _pending_initial=False,
            _pending_add=None, _last_position_qty=1.0, _total_buys=1,
            _vol_stop_price=80.0, _next_buy_price=105.0,
            _avg_price=100.0, _blocked_entry=False, _blocked_add=False,
            _exit_pending=False, _exit_win=False, _restart_l2=None,
        )
        fake._sync_fills = lambda: Turtle._sync_fills(fake)
        fake._pyramid_buy = lambda *args: Turtle._pyramid_buy(fake, *args)
        fake._submit = lambda *args: Turtle._submit(fake, *args)
        fake._qty = lambda *args: Turtle._qty(fake, *args)
        with patch.object(module, 'sizing_snapshot', side_effect=[
            RuntimeError('snapshot unavailable'), (100000.0, 0.0, 0.0),
        ]), patch.object(module, 'emit_order_sizing_approved'):
            with self.assertRaisesRegex(RuntimeError, 'snapshot unavailable'):
                Turtle.on_bar(fake, bar)
            self.assertIsNone(fake._pending_add)
            self.assertFalse(fake._blocked_add)
            fake.submit_order.assert_not_called()
            Turtle.on_bar(fake, bar)
        self.assertIsNotNone(fake._pending_add)
        fake.submit_order.assert_called_once()

    def test_protective_exit_does_not_need_sizing_snapshot(self):
        state = {'long': True}
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            _pending_orders=lambda: [], portfolio=SimpleNamespace(is_net_long=lambda _: state['long']),
            close_all_positions=Mock(), cancel_order=Mock(), _clear_buy=Mock(),
            _exit_win=False, _exit_pending=True, _restart_l2=None,
        )
        from strategies.connecticut_turtle_l1_l2_pyramid_long import strategy as module
        with patch.object(module, 'sizing_snapshot', side_effect=RuntimeError('snapshot unavailable')):
            Turtle._finish_exit(fake)
        fake.close_all_positions.assert_called_once()
        self.assertTrue(fake._exit_pending)
