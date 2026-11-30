import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from strategies.consecutive_up_down_reverse_sl_tp import strategy as module


class V3SizingTests(unittest.TestCase):
    """当前权益、持仓和待成交开仓单共同约束下一笔订单。"""

    def _fake(self):
        return SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000.0, leverage=1.0,
                order_fraction=.3, max_total_exposure_fraction=.3,
                max_equivalent_leverage=1.0, instrument_id='BTCUSDT-PERP.BINANCE'),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                min_notional=None, make_qty=lambda raw, **_: SimpleNamespace(as_double=lambda: raw)),
            order_factory=SimpleNamespace(market=Mock()), submit_order=Mock(),
        )

    def test_existing_exposure_and_equity_loss_reject_next_order(self):
        fake = self._fake()
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, 'sizing_snapshot', return_value=(equity, gross, reserved)), \
                 patch.object(module, 'emit_order_sizing_rejection') as rejected:
                self.assertIsNone(module.ConsecutiveUpDownReverseSlTp._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')
                fake.submit_order.assert_not_called()

    def test_runtime_snapshot_error_stays_runtime_error(self):
        fake = self._fake()
        with patch.object(module, 'sizing_snapshot', side_effect=RuntimeError('snapshot unavailable')), \
             patch.object(module, 'emit_order_sizing_rejection') as rejected:
            with self.assertRaisesRegex(RuntimeError, 'snapshot unavailable'):
                module.ConsecutiveUpDownReverseSlTp._qty(fake, 100.0)
            rejected.assert_not_called()
            fake.submit_order.assert_not_called()


class V3ContinuousBarTests(unittest.TestCase):
    """单根反手信号须等旧仓真实 flat，目标消费后不得无信号重开。"""

    def test_one_bar_reversal_waits_for_flat(self):
        from nautilus_trader.model.enums import OrderSide
        cls = module.ConsecutiveUpDownReverseSlTp
        state = {'long': True}
        pending = []
        bar_type = object()
        price = SimpleNamespace(as_double=lambda: 100.0)
        bar = SimpleNamespace(bar_type=bar_type, close=price, high=price, low=price, open=price)
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE', allow_direct_reverse=True, direction=0, long_stop_loss_pct=2.0, long_take_profit_pct=2.0,
                                   short_stop_loss_pct=2.0, short_take_profit_pct=2.0,
                                   stop_loss_pct=2.0, take_profit_pct=2.0),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long'], is_net_short=lambda _: False),
            _pending_target=0, _blocked_signal=0, _closing_for_reversal=False,
            _protective_closing=False,
            _exit_triggered=Mock(return_value=False), _clear_exit_levels=Mock(),
            _pending_orders=lambda: pending[:], cancel_order=Mock(), close_all_positions=Mock(),
            _enter=Mock(return_value=True),
        )
        signals = iter(({'long_signal': False, 'short_signal': True, 'requested_long': False, 'requested_short': True, 'atr': 1.0}, {'long_signal': False, 'short_signal': False, 'requested_long': False, 'requested_short': False, 'atr': 1.0}, {'long_signal': False, 'short_signal': False, 'requested_long': False, 'requested_short': False, 'atr': 1.0}))
        fake._advance = lambda *_args, **_kwargs: next(signals)
        fake._rebalance = lambda desired, *args: cls._rebalance(fake, desired, *args)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        fake._enter.assert_not_called()
        pending.append(SimpleNamespace(is_reduce_only=True, is_pending_cancel=False))
        cls.on_bar(fake, bar)
        fake._enter.assert_not_called()
        pending.clear()
        state['long'] = False
        cls.on_bar(fake, bar)
        self.assertEqual(fake._pending_target, 0)
        self.assertEqual(fake._enter.call_count, 1)
        self.assertEqual(fake._enter.call_args.args[0], OrderSide.SELL)


class V3ApprovedSizingTests(unittest.TestCase):
    """杠杆只线性放大目标名义额，合约乘数进入数量换算。"""

    def test_linear_leverage_and_contract_multiplier(self):
        fake = V3SizingTests()._fake()
        fake.instrument.multiplier = 2.0
        fake.config.max_total_exposure_fraction = 1.0
        fake.config.max_equivalent_leverage = 3.0
        observed = []
        with patch.object(module, 'sizing_snapshot', return_value=(200000.0, 0.0, 0.0)), \
             patch.object(module, 'emit_order_sizing_approved') as approved:
            for leverage in (1.0, 2.0):
                fake.config.leverage = leverage
                quantity = module.ConsecutiveUpDownReverseSlTp._qty(fake, 100.0)
                observed.append(quantity.as_double())
            self.assertEqual(observed, [300.0, 600.0])
            self.assertEqual(approved.call_count, 2)


class V3ProtectiveCloseTests(unittest.TestCase):
    """保护退出先撤旧开仓，部分成交的 reduce-only 余单不重复平仓。"""

    def test_pending_open_and_reduce_only_are_respected(self):
        cls = module.ConsecutiveUpDownReverseSlTp
        state = {'long': True}
        opening = SimpleNamespace(is_reduce_only=False, is_pending_cancel=False)
        reducing = SimpleNamespace(is_reduce_only=True, is_pending_cancel=False)
        pending = [opening]
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id='BTCUSDT-PERP.BINANCE'),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long'], is_net_short=lambda _: False),
            _pending_orders=lambda: pending[:], _protective_closing=True,
            _protective_close_sent=False, cancel_order=Mock(), close_all_positions=Mock(),
        )
        cls._drive_protective_close(fake)
        fake.cancel_order.assert_called_once_with(opening)
        fake.close_all_positions.assert_not_called()
        pending[:] = [reducing]
        cls._drive_protective_close(fake)
        fake.close_all_positions.assert_not_called()
        pending.clear()
        cls._drive_protective_close(fake)
        fake.close_all_positions.assert_called_once_with(fake.config.instrument_id, reduce_only=True)
        cls._drive_protective_close(fake)
        fake.close_all_positions.assert_called_once()
        state['long'] = False
        cls._drive_protective_close(fake)
        self.assertFalse(fake._protective_closing)
