import unittest
from nautilus_trader.model.enums import OrderSide
from strategies.cvd_divergence.strategy import CvdDivergence

class ProtectionLifecycleTests(unittest.TestCase):
    def _double(self, *, closed=True):
        from types import SimpleNamespace, MethodType
        from unittest.mock import Mock
        strategy = SimpleNamespace(
            config=SimpleNamespace(instrument_id='TEST', take_profit_pct=10., stop_loss_pct=5.),
            _halt_entries=False, _entry_order_ids={'entry'}, _exit_order_ids=set(),
            cache=SimpleNamespace(order=lambda ident: SimpleNamespace(is_closed=closed)),
            cancel_all_orders=Mock(), close_all_positions=Mock(),
            _place_exits=Mock(), _cancel_exits=Mock(),
        )
        strategy._emergency_close=MethodType(CvdDivergence._emergency_close,strategy)
        return strategy

    def test_partial_entry_halts_and_flattens_instead_of_losing_remaining_fill(self):
        from types import SimpleNamespace
        strategy=self._double(closed=False)
        CvdDivergence.on_order_filled(strategy,SimpleNamespace(client_order_id='entry'))
        self.assertTrue(strategy._halt_entries)
        self.assertIn('entry',strategy._entry_order_ids)
        strategy.cancel_all_orders.assert_called_once_with('TEST')
        strategy.close_all_positions.assert_called_once_with('TEST',reduce_only=True)
        strategy._place_exits.assert_not_called()
        # A later entry fill while halted is flattened; it never re-arms a new target.
        CvdDivergence.on_order_filled(strategy,SimpleNamespace(client_order_id='entry'))
        self.assertEqual(strategy.close_all_positions.call_count,2)
        strategy._place_exits.assert_not_called()

    def test_complete_entry_arms_protection(self):
        from types import SimpleNamespace
        strategy=self._double()
        event=SimpleNamespace(client_order_id='entry')
        CvdDivergence.on_order_filled(strategy,event)
        strategy._place_exits.assert_called_once_with(event)
        self.assertNotIn('entry',strategy._entry_order_ids)

    def test_protection_rejection_and_partial_exit_halt(self):
        from types import SimpleNamespace
        for partial in (False,True):
            strategy=self._double(closed=not partial)
            strategy._exit_order_ids={'stop','take-profit'}
            event=SimpleNamespace(client_order_id='stop')
            method=CvdDivergence.on_order_filled if partial else CvdDivergence.on_order_rejected
            method(strategy,event)
            self.assertTrue(strategy._halt_entries)
            self.assertEqual(strategy._exit_order_ids,set())
            strategy.close_all_positions.assert_called_once_with('TEST',reduce_only=True)

    def test_exit_orders_use_filled_quantity_and_reduce_only(self):
        from types import SimpleNamespace
        strategy=self._double()
        submitted=[]
        def order(**kwargs):
            return SimpleNamespace(client_order_id=str(len(submitted))+str(kwargs),**kwargs)
        strategy.instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda:.01),make_price=lambda value:value)
        strategy.order_factory=SimpleNamespace(limit=order,stop_market=order)
        strategy.submit_order=submitted.append
        quantity=object()
        event=SimpleNamespace(last_px=SimpleNamespace(as_double=lambda:100.),order_side=OrderSide.BUY,last_qty=quantity)
        CvdDivergence._place_exits(strategy,event)
        self.assertEqual(len(submitted),2)
        self.assertTrue(all(item.quantity is quantity and item.reduce_only for item in submitted))
        self.assertEqual(submitted[0].trigger_price,95.)
        self.assertAlmostEqual(submitted[1].price,110.)

    def test_cancel_ack_does_not_forget_late_fill_after_emergency(self):
        from types import SimpleNamespace
        strategy = self._double(closed=False)
        event = SimpleNamespace(client_order_id='entry')
        CvdDivergence.on_order_filled(strategy, event)
        CvdDivergence.on_order_canceled(strategy, event)
        CvdDivergence.on_order_filled(strategy, event)
        self.assertEqual(strategy.close_all_positions.call_count, 2)

    def test_unexpected_protection_cancel_flattens(self):
        from types import SimpleNamespace
        strategy = self._double()
        strategy._exit_order_ids = {'stop'}
        CvdDivergence.on_order_canceled(strategy, SimpleNamespace(client_order_id='stop'))
        self.assertTrue(strategy._halt_entries)
        strategy.close_all_positions.assert_called_once_with('TEST', reduce_only=True)

    def test_invalid_protection_price_flattens(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        strategy = self._double()
        strategy.instrument = SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: .01),
            make_price=Mock(side_effect=ValueError('invalid price')))
        strategy.order_factory = SimpleNamespace(limit=Mock(), stop_market=Mock())
        strategy.submit_order = Mock()
        event = SimpleNamespace(last_px=SimpleNamespace(as_double=lambda: 1.),
            order_side=OrderSide.BUY, last_qty=1)
        CvdDivergence._place_exits(strategy, event)
        strategy.submit_order.assert_not_called()
        strategy.close_all_positions.assert_called_once_with('TEST', reduce_only=True)


if __name__ == "__main__":
    unittest.main()
