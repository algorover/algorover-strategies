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

from strategies.concept_dual_supertrend.strategy import ConceptDualSupertrendStrategy, ConceptDualSupertrendStrategyConfig


class ManagedBehaviorTest(unittest.TestCase):
    def _strategy(self):
        config = json.loads((Path(__file__).parents[1] / 'configs/default.json').read_text())['strategy']
        config['instrument_id'] = InstrumentId.from_str(config['instrument_id'])
        config['bar_type'] = BarType.from_str(config['bar_type'])
        return ConceptDualSupertrendStrategy(ConceptDualSupertrendStrategyConfig(**config))

    def test_first_order_and_filled_or_reserved_second_order_cap(self):
        strategy = self._strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=Quantity.from_str('0.01'), min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f'{raw:.2f}'),
        )
        with patch('strategies.concept_dual_supertrend.strategy.sizing_snapshot', return_value=(100000, 0, 0)):
            self.assertEqual(strategy._qty(65.999).as_double(), 1.0)
        for gross, reserved in ((999950, 0), (0, 999950)):
            with patch('strategies.concept_dual_supertrend.strategy.sizing_snapshot', return_value=(100000, gross, reserved)), \
                 patch('strategies.concept_dual_supertrend.strategy.emit_order_sizing_rejection') as rejected:
                self.assertIsNone(strategy._qty(65.999))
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
            strategy._rebalance(65.999)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            state['pending'] = True
            strategy._rebalance(65.999)
            qty.assert_not_called(); submit.assert_not_called()
            state['pending'] = False
            strategy._rebalance(65.999)  # 平仓被拒或撤销，旧仓仍在。
            self.assertEqual(close.call_count, 2)
            state['short'] = False
            strategy._rebalance(65.999)
            factory.return_value.market.assert_called_once()
            submit.assert_called_once()
            self.assertIsNone(strategy._target_side)

    def test_real_bar_flip_waits_for_close_fill_then_opens_once(self):
        strategy = self._strategy(); strategy.instrument = object()
        state = {'short': True, 'pending': False}
        cache = SimpleNamespace(orders_open=lambda **_: [SimpleNamespace(is_reduce_only=True, is_pending_cancel=False, side=OrderSide.SELL)] if state['pending'] else [], orders_inflight=lambda **_: [])
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state['short'])
        bar = SimpleNamespace(high=SimpleNamespace(as_double=lambda: 67.0),
                              low=SimpleNamespace(as_double=lambda: 64.0),
                              close=SimpleNamespace(as_double=lambda: 65.999))
        with patch.object(type(strategy), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), 'portfolio', new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy.fast, 'update'), \
             patch.object(strategy.slow, 'update', side_effect=[(1, True, False), (1, False, False), (1, False, False), (1, False, False)]), \
             patch.object(strategy, 'close_all_positions') as close, \
             patch.object(strategy, '_qty', return_value=Quantity.from_str('1')) as qty, \
             patch.object(type(strategy), 'order_factory', new_callable=PropertyMock), \
             patch.object(strategy, 'submit_order') as submit:
            strategy._process_bar(bar, allow_orders=True)
            close.assert_called_once(); submit.assert_not_called()
            state['pending'] = True
            strategy._process_bar(bar, allow_orders=True)
            close.assert_called_once(); qty.assert_not_called()
            state['pending'] = False; state['short'] = False
            strategy._process_bar(bar, allow_orders=True)
            submit.assert_called_once(); qty.assert_called_once()
            strategy._process_bar(bar, allow_orders=True)
            submit.assert_called_once()  # 持续同向、无新翻转，不重复开仓。

    def test_snapshot_fault_keeps_one_bar_signal_until_recovery(self):
        strategy = self._strategy()
        strategy.instrument = SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                              make_qty=lambda raw, round_down: Quantity.from_str(f'{raw:.2f}'))
        cache = SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: [])
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False)
        with patch.object(type(strategy), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), 'portfolio', new_callable=PropertyMock, return_value=portfolio), \
             patch.object(type(strategy), 'order_factory', new_callable=PropertyMock), \
             patch.object(strategy, 'submit_order') as submit, \
             patch('strategies.concept_dual_supertrend.strategy.sizing_snapshot', side_effect=[RuntimeError('snapshot unavailable'), (100000, 0, 0)]):
            strategy._target_side = OrderSide.BUY
            strategy._rebalance(65.999)
            self.assertEqual(strategy._target_side, OrderSide.BUY)
            submit.assert_not_called()
            strategy._rebalance(65.999)
            submit.assert_called_once()

    def test_bar_flip_cancels_conflicting_inflight_open_and_converges_after_partial_fill(self):
        strategy = self._strategy(); strategy.instrument = object()
        stale = SimpleNamespace(is_reduce_only=False, is_pending_cancel=False, side=OrderSide.SELL)
        state = {'short': False, 'inflight': [stale]}
        cache = SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: state['inflight'])
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state['short'])
        bar = SimpleNamespace(high=SimpleNamespace(as_double=lambda: 67.0),
                              low=SimpleNamespace(as_double=lambda: 64.0),
                              close=SimpleNamespace(as_double=lambda: 65.999))
        with patch.object(type(strategy), 'cache', new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), 'portfolio', new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy.fast, 'update'), \
             patch.object(strategy.slow, 'update', side_effect=[(1, True, False)] + [(1, False, False)] * 4), \
             patch.object(strategy, 'cancel_order') as cancel, \
             patch.object(strategy, 'close_all_positions') as close, \
             patch.object(strategy, '_qty', return_value=Quantity.from_str('1')), \
             patch.object(type(strategy), 'order_factory', new_callable=PropertyMock), \
             patch.object(strategy, 'submit_order') as submit:
            strategy._process_bar(bar, allow_orders=True)
            cancel.assert_called_once_with(stale); submit.assert_not_called()
            stale.is_pending_cancel = True
            strategy._process_bar(bar, allow_orders=True)
            cancel.assert_called_once(); submit.assert_not_called()
            state['inflight'] = []; state['short'] = True  # 撤单前已有部分成交。
            strategy._process_bar(bar, allow_orders=True)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            strategy._process_bar(bar, allow_orders=True)  # 平仓拒/撤后旧仓仍在。
            self.assertEqual(close.call_count, 2)
            state['short'] = False
            strategy._process_bar(bar, allow_orders=True)
            submit.assert_called_once()
