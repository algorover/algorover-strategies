import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.consecutive_down_up_atr_stop_long import strategy as module


def _real_config():
    return module.ConsecutiveDownUpAtrStopLongConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        atr_stop_mult=2.0,
    )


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
                self.assertIsNone(module.ConsecutiveDownUpAtrStopLong._qty(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs['error'].code.value,
                                 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')
                fake.submit_order.assert_not_called()

    def test_runtime_snapshot_error_stays_runtime_error(self):
        fake = self._fake()
        with patch.object(module, 'sizing_snapshot', side_effect=RuntimeError('snapshot unavailable')), \
             patch.object(module, 'emit_order_sizing_rejection') as rejected:
            with self.assertRaisesRegex(RuntimeError, 'snapshot unavailable'):
                module.ConsecutiveDownUpAtrStopLong._qty(fake, 100.0)
            rejected.assert_not_called()
            fake.submit_order.assert_not_called()


class V3ContinuousBarTests(unittest.TestCase):
    """同一连续信号的 sizing 拒绝不逐根重试，信号消退后可再次进场。"""

    def test_sizing_refusal_latches_until_signal_fades(self):
        cls = module.ConsecutiveDownUpAtrStopLong if hasattr(module, 'ConsecutiveDownUpAtrStopLong') else module.ConsecutiveDownUpReversalLong
        bar_type = object()
        price = SimpleNamespace(as_double=lambda: 100.0)
        bar = SimpleNamespace(bar_type=bar_type, close=price, high=price)
        states = iter(({'entry': True, 'exit': False}, {'entry': True, 'exit': False},
                       {'entry': False, 'exit': False}, {'entry': True, 'exit': False}))
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=_real_config(),
            portfolio=SimpleNamespace(is_net_long=lambda _: False),
            _closing_protection=False, _active=False, _blocked_entry=False,
            _stop_loss=0.0, _stop_price=0.0, _closes=[100.0],
            _advance=lambda *_args, **_kwargs: next(states), _has_pending=lambda: False,
            _enter=Mock(return_value=False), close_all_positions=Mock(),
        )
        for _ in range(4):
            cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
        fake.close_all_positions.assert_not_called()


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
                quantity = module.ConsecutiveDownUpAtrStopLong._qty(fake, 100.0)
                observed.append(quantity.as_double())
            self.assertEqual(observed, [300.0, 600.0])
            self.assertEqual(approved.call_count, 2)


class V3SameBarProtectionTests(unittest.TestCase):
    """同根开仓后 ATR 保护成立：撤 opening，竞态成交后只平真实仓。"""

    def _harness(self):
        cls = module.ConsecutiveDownUpAtrStopLong
        bar_type = object()
        close = SimpleNamespace(as_double=lambda: 100.0)
        high = SimpleNamespace(as_double=lambda: 120.0)
        bar = SimpleNamespace(bar_type=bar_type, close=close, high=high)
        state = {'long': False, 'filled': 0.0}
        opening = SimpleNamespace(is_reduce_only=False, is_pending_cancel=False,
                                  is_closed=False, filled_qty=SimpleNamespace(as_double=lambda: state['filled']))
        reducing = SimpleNamespace(is_reduce_only=True, is_pending_cancel=False,
                                   is_closed=False, filled_qty=SimpleNamespace(as_double=lambda: 0.0))
        pending = []
        created = []
        def market(**_kwargs):
            order = opening if not created else SimpleNamespace(is_reduce_only=False,
                is_pending_cancel=False, is_closed=False,
                filled_qty=SimpleNamespace(as_double=lambda: 0.0))
            created.append(order)
            return order
        def submit(order):
            pending.append(order)
        def cancel(order):
            order.is_pending_cancel = True
        def close_all(*_args, **_kwargs):
            pending.append(reducing)
        state_values = [{'entry': True, 'exit': False, 'atr': 5.0}]
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=_real_config(),
            portfolio=SimpleNamespace(is_net_long=lambda _: state['long']),
            cache=SimpleNamespace(orders_open=lambda **_: pending[:], orders_inflight=lambda **_: []),
            id='strategy-1', _closes=[100.0], _active=False, _blocked_entry=False,
            _closing_protection=False, _protective_close_sent=False, _entry_order=None,
            _stop_loss=0.0, _stop_price=0.0,
            _advance=lambda *_args, **_kwargs: state_values.pop(0) if state_values else {'entry': False, 'exit': False, 'atr': 5.0},
            _qty=Mock(return_value=object()),
            order_factory=SimpleNamespace(market=Mock(side_effect=market)),
            submit_order=Mock(side_effect=submit), cancel_order=Mock(side_effect=cancel),
            close_all_positions=Mock(side_effect=close_all),
        )
        fake._enter = lambda price: cls._enter(fake, price)
        fake._pending_orders = lambda: cls._pending_orders(fake)
        fake._has_pending = lambda: cls._has_pending(fake)
        fake._drive_protective_exit = lambda: cls._drive_protective_exit(fake)
        return cls, fake, bar, state, opening, reducing, pending

    def test_nonempty_atr_same_bar_stop_cancels_submitted_before_cache(self):
        cls, fake, bar, _, opening, _, pending = self._harness()
        # 模拟 submit_order 已返回，而 Cache 还未列出 SUBMITTED/PENDING_UPDATE。
        self.assertEqual(fake.config.atr_stop_mult, 2.0)
        fake.submit_order.side_effect = lambda order: None
        opening.status = 'PENDING_UPDATE'
        cls.on_bar(fake, bar)
        self.assertEqual(pending, [])
        self.assertTrue(opening.is_pending_cancel)
        self.assertTrue(fake._closing_protection)
        fake.close_all_positions.assert_not_called()

    def test_cancel_without_fill_then_fresh_signal_can_enter(self):
        cls, fake, bar, state, opening, _, pending = self._harness()
        cls.on_bar(fake, bar)
        self.assertTrue(fake._closing_protection)
        self.assertTrue(opening.is_pending_cancel)
        fake.close_all_positions.assert_not_called()
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_not_called()
        opening.is_closed = True
        pending.clear()
        cls.on_bar(fake, bar)
        self.assertFalse(fake._closing_protection)
        self.assertFalse(fake._active)
        self.assertEqual(fake.submit_order.call_count, 1)
        fake._advance = lambda *_args, **_kwargs: {'entry': True, 'exit': False, 'atr': None}
        cls.on_bar(fake, bar)
        self.assertEqual(fake.submit_order.call_count, 2)

    def test_cancel_fill_race_reduces_once_and_reject_stays_locked(self):
        cls, fake, bar, state, opening, reducing, pending = self._harness()
        cls.on_bar(fake, bar)
        state['filled'] = .5
        state['long'] = True
        opening.is_closed = True
        pending.clear()
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once_with(fake.config.instrument_id, reduce_only=True)
        self.assertTrue(fake._closing_protection)
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        # venue 拒绝/取消 reduce-only 后仍有仓位：保留保护锁，不逐 bar 盲重投。
        reducing.is_closed = True
        pending.clear()
        cls.on_bar(fake, bar)
        fake.close_all_positions.assert_called_once()
        self.assertTrue(fake._closing_protection)
        self.assertEqual(fake.submit_order.call_count, 1)
        state['long'] = False
        cls.on_bar(fake, bar)
        self.assertFalse(fake._closing_protection)


class V3ProtectionEventTests(unittest.TestCase):
    """原生 order 事件由 Runtime 处理；策略日志仅提示保护锁仍有效。"""

    def test_rejected_reduce_only_keeps_lock_and_safe_log(self):
        cls = module.ConsecutiveDownUpAtrStopLong
        order = SimpleNamespace(is_reduce_only=True)
        event = SimpleNamespace(client_order_id='close-1', reason='secret=must-not-log')
        fake = SimpleNamespace(
            _closing_protection=True,
            cache=SimpleNamespace(order=lambda _: order),
            log=SimpleNamespace(error=Mock()),
        )
        fake._report_protective_order_terminal = lambda event, outcome: cls._report_protective_order_terminal(fake, event, outcome)
        cls.on_order_rejected(fake, event)
        fake.log.error.assert_called_once()
        self.assertNotIn('secret', fake.log.error.call_args.args[0])
        self.assertTrue(fake._closing_protection)
