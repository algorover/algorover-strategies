"""Real core sizing under explicit offline cache/portfolio doubles."""
import contextlib
from decimal import Decimal as D
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity as Q, Price
from nautilus_trader.trading.strategy import Strategy
from strategies.round_grid_mm_v29.strategy import RoundGridMmV29, RoundGridMmV29Config
from strategies.round_grid_mm_v29.sizing import approve_tp

PACKAGE=Path(__file__).resolve().parents[1]


@unittest.skipUnless(getattr(Strategy, '__offline__', False), 'Use the explicit offline transport runner')
class SizingTests(unittest.TestCase):
    def setUp(self):
        self.output=io.StringIO();r=contextlib.redirect_stdout(self.output);r.__enter__();self.addCleanup(r.__exit__,None,None,None)

    def owner(self, **changes):
        v=json.loads((PACKAGE/'configs/default.json').read_text())['strategy'];v.update(changes)
        o=RoundGridMmV29(RoundGridMmV29Config.parse(json.dumps(v).encode()))
        o.equity=float(v['initial_capital']);o.orders={};o.positions=[]
        o.instrument=NS(multiplier=D(1),size_increment=Q('.1'),min_quantity=Q('.1'),max_quantity=None,
            min_notional=Q('5'),is_inverse=False,quote_currency='USDT',get_settlement_currency=lambda:'USDT',
            price_increment=Price('.1'),make_qty=lambda x,**kw:Q(str(x)),make_price=lambda x:Price(str(x)))
        o.portfolio=NS(equity=lambda **kw:{'USDT':o.equity})
        o.cache=NS(instrument=lambda i:o.instrument,price=lambda i,t:100.,positions_open=lambda **kw:o.positions,
            orders_open=lambda **kw:[x for x in o.orders.values() if not x.is_closed],orders_inflight=lambda **kw:[],order=lambda i:o.orders.get(i))
        o._directional_capacity_allows=lambda *a:True
        return o

    def test_budget_scales_with_capital_and_leverage(self):
        o=self.owner();self.assertEqual(o._grid_quantity('grid_bid',100,100),Q('12.5'))
        o=self.owner(initial_capital=5000);self.assertEqual(o._grid_quantity('grid_bid',100,100),Q('.6'))
        o=self.owner(leverage=10);self.assertEqual(o._grid_quantity('grid_bid',100,100),Q('25'))

    def test_multiplier_and_step_floor(self):
        o=self.owner();o.instrument.multiplier=D('.01');o.instrument.size_increment=Q(3)
        self.assertEqual(o._grid_quantity('grid_bid',100,100),Q(1248))

    def test_equity_cap_and_event_contract(self):
        o=self.owner(max_equivalent_leverage=.01);self.assertIsNone(o._grid_quantity('grid_bid',100,100))
        e=json.loads(self.output.getvalue().split('EDGE_EVENT ')[-1])
        self.assertEqual(e['error']['code'],'order_sizing_exposure_limit_exceeded')
        self.assertEqual(e['error']['effect'],'known_no_effect');self.assertFalse(e['error']['retry_safe'])

    def test_snapshot_unavailable_is_typed_rejection(self):
        o=self.owner();o.portfolio=NS()
        self.assertIsNone(o._grid_quantity('grid_bid',100,100));self.assertIn('order_sizing_invalid_exposure_limit',self.output.getvalue())

    def order(self,o,ident,quantity):
        order=NS(client_order_id=ident,instrument_id=o.config.instrument_id,quantity=Q(quantity),leaves_qty=Q(quantity),price=Price(100),is_closed=False,reduce_only=False,side=OrderSide.BUY)
        o.orders[ident]=order;return order

    def test_opening_reserved_counts_for_new_parent(self):
        o=self.owner(max_equivalent_leverage=.02);self.order(o,'existing',10)
        self.assertIsNone(o._grid_quantity('grid_bid',100,100))

    def test_tp_not_exempt_from_exposure_cap(self):
        o=self.owner(max_equivalent_leverage=.01)
        self.assertFalse(approve_tp(o,Q(20),Price(100)))

    def test_tp_modification_excludes_only_replaced_order(self):
        o=self.owner(max_equivalent_leverage=.02);self.order(o,'old',15)
        self.assertFalse(approve_tp(o,Q(20),Price(100)))
        self.assertTrue(approve_tp(o,Q(20),Price(100),exclude='old'))
        self.order(o,'another',1)
        self.assertFalse(approve_tp(o,Q(20),Price(100),exclude='old'))

    def test_current_position_counts_against_tp(self):
        o=self.owner(max_equivalent_leverage=.02)
        o.positions=[NS(instrument_id=o.config.instrument_id,quantity=Q(15),signed_qty=15)]
        self.assertFalse(approve_tp(o,Q(6),Price(100)))

    def test_zero_quantity_rejected(self):
        o=self.owner(order_fraction=1e-10)
        self.assertIsNone(o._grid_quantity('grid_bid',100,100));self.assertIn('order_size_below_minimum',self.output.getvalue())

    def test_start_rejects_other_strategy_position(self):
        o=self.owner();o.positions=[NS()];o.stop=MagicMock();o.on_start();o.stop.assert_called_once()

    def test_stop_retains_original_leave_orders_policy(self):
        o=self.owner();o.unsubscribe_quote_ticks=MagicMock();o.cancel_all_orders=MagicMock();o.close_all_positions=MagicMock()
        o.on_stop();self.assertTrue(o._stopping);o.cancel_all_orders.assert_not_called();o.close_all_positions.assert_not_called()

    def test_tp_submit_gate_is_used(self):
        o=self.owner();o.order_factory=MagicMock();o.submit_order=MagicMock()
        with patch('strategies.round_grid_mm_v29.strategy.approve_tp',return_value=False):
            o._submit_tp_order(('tp_ask',110.,100.),Price(110),Q(1))
        o.submit_order.assert_not_called();o.order_factory.limit.assert_not_called()
