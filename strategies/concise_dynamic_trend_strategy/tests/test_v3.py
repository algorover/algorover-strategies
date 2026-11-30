from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.concise_dynamic_trend_strategy.strategy import ConciseDynamicTrendStrategy, ConciseDynamicTrendStrategyConfig


class ManagedBehaviorTest(unittest.TestCase):
    def _strategy(self, **overrides):
        config = json.loads((Path(__file__).parents[1] / 'configs/default.json').read_text())['strategy']
        config['instrument_id'] = InstrumentId.from_str(config['instrument_id'])
        config['bar_type'] = BarType.from_str(config['bar_type'])
        config.update(overrides)
        return ConciseDynamicTrendStrategy(ConciseDynamicTrendStrategyConfig(**config))

    def test_nonzero_native_bracket_parameters_still_rejected(self):
        for override in ({'stop_loss_ticks': 1}, {'take_profit_ticks': 1}):
            with self.assertRaisesRegex(ValueError, 'native intrabar orders'):
                self._strategy(**override)

    def test_first_order_and_filled_or_reserved_second_order_cap(self):
        strategy = self._strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=Quantity.from_str('0.001'), min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f'{raw:.3f}'),
        )
        with patch('strategies.concise_dynamic_trend_strategy.strategy.sizing_snapshot', return_value=(100000, 0, 0)):
            self.assertEqual(strategy._qty(60274.7).as_double(), 1.0)
        for gross, reserved in ((1000000.0, 0.0), (0.0, 1000000.0)):
            with patch('strategies.concise_dynamic_trend_strategy.strategy.sizing_snapshot', return_value=(100000, gross, reserved)), \
                 patch('strategies.concise_dynamic_trend_strategy.strategy.emit_order_sizing_rejection') as rejected:
                self.assertIsNone(strategy._qty(60274.7))
            self.assertEqual(rejected.call_args.kwargs['error'].code.value, 'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')

    def test_reversal_waits_for_real_flat_and_retries_rejected_close(self):
        strategy = self._strategy(); strategy.instrument = object()
        state = {'short': True, 'pending': False}
        cache = SimpleNamespace(orders_open=lambda **_: [SimpleNamespace(is_reduce_only=True, is_pending_cancel=False, side=OrderSide.SELL)] if state['pending'] else [], orders_inflight=lambda **_: [])
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state['short'])
        with patch.object(type(strategy), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), 'portfolio', new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, 'close_all_positions') as close, \
             patch.object(strategy, '_qty', return_value=Quantity.from_str('1')) as qty, \
             patch.object(type(strategy), 'order_factory', new_callable=PropertyMock) as factory, \
             patch.object(strategy, 'submit_order') as submit:
            strategy._target_side = OrderSide.BUY
            strategy._rebalance(60274.7, is_long=False, is_short=True)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            state['pending'] = True
            self.assertTrue(strategy._has_pending())
            qty.assert_not_called(); submit.assert_not_called()
            state['pending'] = False
            strategy._rebalance(60274.7, is_long=False, is_short=True)
            self.assertEqual(close.call_count, 2)
            strategy._rebalance(60274.7, is_long=False, is_short=False)
            factory.return_value.market.assert_called_once()
            submit.assert_called_once()

    def test_real_bar_alert_waits_for_close_fill_and_one_way_exit(self):
        strategy = self._strategy(); strategy.instrument = object()
        state = {'short': True, 'pending': False}
        cache = SimpleNamespace(orders_open=lambda **_: [SimpleNamespace(is_reduce_only=True, is_pending_cancel=False, side=OrderSide.SELL)] if state['pending'] else [], orders_inflight=lambda **_: [])
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state['short'])
        bar = SimpleNamespace(bar_type=strategy.signal_bar_type, close=SimpleNamespace(as_double=lambda: 60274.7))
        with patch.object(type(strategy), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), 'portfolio', new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, '_advance_bar', side_effect=[(True, False), (False, False), (False, False), (False, False)]), \
             patch.object(strategy, 'close_all_positions') as close, \
             patch.object(strategy, '_qty', return_value=Quantity.from_str('1')), \
             patch.object(type(strategy), 'order_factory', new_callable=PropertyMock), \
             patch.object(strategy, 'submit_order') as submit:
            strategy.on_bar(bar)
            close.assert_called_once(); submit.assert_not_called()
            state['pending'] = True
            strategy.on_bar(bar)
            close.assert_called_once()
            state['pending'] = False; state['short'] = False
            strategy.on_bar(bar)
            submit.assert_called_once()
            strategy.on_bar(bar)
            submit.assert_called_once()
        one_way = self._strategy(trade_type='LONG'); one_way.instrument = object()
        long_state = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        with patch.object(type(one_way), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(one_way), 'portfolio', new_callable=PropertyMock, return_value=long_state), \
             patch.object(one_way, '_advance_bar', return_value=(False, True)), \
             patch.object(one_way, 'close_all_positions') as exit_order, \
             patch.object(one_way, 'submit_order') as open_order:
            one_way.on_bar(bar)
            exit_order.assert_called_once_with(one_way.config.instrument_id, reduce_only=True)
            open_order.assert_not_called()

    def test_snapshot_fault_keeps_one_bar_alert_until_recovery(self):
        strategy = self._strategy()
        strategy.instrument = SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                              make_qty=lambda raw, round_down: Quantity.from_str(f'{raw:.3f}'))
        with patch.object(type(strategy), 'order_factory', new_callable=PropertyMock), \
             patch.object(strategy, 'submit_order') as submit, \
             patch('strategies.concise_dynamic_trend_strategy.strategy.sizing_snapshot', side_effect=[RuntimeError('snapshot unavailable'), (100000, 0, 0)]):
            strategy._target_side = OrderSide.BUY
            strategy._rebalance(60274.7, is_long=False, is_short=False)
            self.assertEqual(strategy._target_side, OrderSide.BUY)
            submit.assert_not_called()
            strategy._rebalance(60274.7, is_long=False, is_short=False)
            submit.assert_called_once()

    def test_one_way_exit_cancels_inflight_open_and_retries_close_until_flat(self):
        strategy = self._strategy(trade_type='LONG'); strategy.instrument = object()
        stale = SimpleNamespace(is_reduce_only=False, is_pending_cancel=False, side=OrderSide.BUY)
        state = {'long': False, 'inflight': [stale]}
        cache = SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: state['inflight'])
        portfolio = SimpleNamespace(is_net_long=lambda _: state['long'], is_net_short=lambda _: False)
        bar = SimpleNamespace(bar_type=strategy.signal_bar_type, close=SimpleNamespace(as_double=lambda: 60274.7))
        with patch.object(type(strategy), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), 'portfolio', new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, '_advance_bar', side_effect=[(False, True)] + [(False, False)] * 4), \
             patch.object(strategy, 'cancel_order') as cancel, \
             patch.object(strategy, 'close_all_positions') as close, \
             patch.object(strategy, 'submit_order') as submit:
            strategy.on_bar(bar)
            cancel.assert_called_once_with(stale)
            self.assertTrue(strategy._exit_requested); submit.assert_not_called()
            stale.is_pending_cancel = True
            strategy.on_bar(bar)
            cancel.assert_called_once(); close.assert_not_called()
            state['inflight'] = []; state['long'] = True  # 先前 opening 部分成交。
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            strategy.on_bar(bar)  # reduce-only 被拒或撤销，继续按真实持仓平仓。
            self.assertEqual(close.call_count, 2)
            state['long'] = False
            strategy.on_bar(bar)
            self.assertFalse(strategy._exit_requested)
            submit.assert_not_called()
