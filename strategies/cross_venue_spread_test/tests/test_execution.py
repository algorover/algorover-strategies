"""Offline transport doubles with real, explicitly selected core risk functions.

These tests do not certify native Nautilus replay or venue execution.
"""
import contextlib
from decimal import Decimal as D
import importlib
import io
import json
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
CORE_SOURCE = os.environ.get('ALGOROVER_TEST_CORE_SOURCE')


class Ident(str):
    @property
    def venue(self):
        return self.rsplit('.', 1)[1]


class Bars(str):
    @property
    def instrument_id(self):
        return Ident(self.rsplit('-1-MINUTE-LAST-EXTERNAL', 1)[0])


@unittest.skipUnless(CORE_SOURCE, 'Set ALGOROVER_TEST_CORE_SOURCE to the pinned core source export')
class CrossVenueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(CORE_SOURCE).resolve()))
        stubs = {n: types.ModuleType(n) for n in (
            'nautilus_trader', 'nautilus_trader.config', 'nautilus_trader.model',
            'nautilus_trader.common', 'nautilus_trader.common.config',
            'nautilus_trader.model.data', 'nautilus_trader.model.identifiers',
            'nautilus_trader.model.objects', 'nautilus_trader.model.enums',
            'nautilus_trader.trading', 'nautilus_trader.trading.strategy')}
        class Config:
            def __init_subclass__(cls, **kw):
                super().__init_subclass__()
        class Strategy:
            def __init__(self, config):
                self.config = config
        stubs['nautilus_trader.common.config'].NautilusConfig = Config
        stubs['nautilus_trader.config'].StrategyConfig = Config
        stubs['nautilus_trader.config'].PositiveFloat = float
        stubs['nautilus_trader.model.data'].BarType = Bars
        stubs['nautilus_trader.model.identifiers'].InstrumentId = Ident
        stubs['nautilus_trader.model.objects'].Quantity = NS(from_decimal=lambda x: x)
        stubs['nautilus_trader.model.enums'].OrderSide = NS(BUY='BUY', SELL='SELL')
        stubs['nautilus_trader.model.enums'].TimeInForce = NS(GTC='GTC')
        stubs['nautilus_trader.trading.strategy'].Strategy = Strategy
        cls.stub_patch = patch.dict(sys.modules, stubs)
        cls.stub_patch.start()
        cls.module = importlib.import_module('strategies.cross_venue_spread_test.strategy')
        cls.sizing = importlib.import_module('algorover_backtest_core.order_sizing')
        cls.gate = importlib.import_module('algorover_backtest_core.exposure_gate')

    @classmethod
    def tearDownClass(cls):
        cls.stub_patch.stop()
        sys.path.remove(str(Path(CORE_SOURCE).resolve()))

    def setUp(self):
        self.output = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def owner(self, **changes):
        values=json.loads((PACKAGE/'configs/default.json').read_text())['strategy'];values.update(changes)
        values['instrument_ids']=tuple(Ident(i) for i in values['instrument_ids'])
        values['bar_types']=tuple(Bars(i) for i in values['bar_types'])
        o=self.module.CrossVenueSpreadTest(NS(**values))
        o.now=60*10**9;o.equity={'BINANCE':5000,'OKX':5000}
        o.prices=dict(zip(o.config.instrument_ids,(D(60000),D(60300))))
        o.orders_cache={};o.position_cache={};o.sent=[];o.canceled=[];o.closed=[];o.subscriptions=[];o.created=[]
        instruments={}
        for ident,multiplier,step in zip(o.config.instrument_ids,('1','.01'),('.001','.1')):
            instruments[ident]=NS(multiplier=D(multiplier),size_increment=D(step),size_precision=-D(step).as_tuple().exponent,
                min_quantity=D(step),min_notional=NS(as_decimal=lambda:D(5)),is_inverse=False,base_currency='BTC',quote_currency='USDT',
                settlement_currency='USDT',get_settlement_currency=lambda:'USDT',taker_fee=D('.0005'))
        o.cache=NS(instrument=lambda i:instruments.get(i),price=lambda i,t:o.prices.get(i),
            positions_open=lambda instrument_id=None:[v for k,v in o.position_cache.items() if instrument_id is None or k==instrument_id],
            orders_open=lambda:[v for v in o.orders_cache.values() if not v.is_closed],orders_inflight=lambda:[],order=lambda i:o.orders_cache.get(i))
        o.portfolio=NS(equity=lambda venue:{'USDT':o.equity[str(venue)]})
        o.clock=NS(timestamp_ns=lambda:o.now)
        def factory(ident,side,quantity,**kw):
            order=NS(client_order_id=f'o{len(o.created)+1}',instrument_id=ident,side=side,quantity=quantity,
                leaves_qty=quantity,filled_qty=D(0),is_closed=False,ts_init=o.now,**kw)
            o.created.append(order);return order
        o.order_factory=NS(market=factory)
        def submit(order,**kw):
            o.sent.append(order);o.orders_cache[order.client_order_id]=order
        o.submit_order=submit
        o.cancel_order=lambda order:o.canceled.append(order)
        o.subscribe_bars=lambda b:o.subscriptions.append(b)
        o.unsubscribe_bars=lambda b:o.subscriptions.remove(b)
        o.cancel_all_orders=lambda i:None
        o.close_all_positions=lambda i,**kw:o.closed.append((i,kw))
        o.on_start();return o

    def bars(self,o,seconds=60,indexes=(0,1)):
        o.now=seconds*10**9
        for i in indexes:
            ident=o.config.instrument_ids[i]
            o.on_bar(NS(bar_type=o.config.bar_types[i],ts_event=o.now,close=o.prices[ident]))

    def fill(self,o,order,qty=None):
        qty=order.leaves_qty if qty is None else qty
        old=o.position_cache.get(order.instrument_id)
        signed=(old.quantity*(1 if old.is_long else -1) if old else D(0))+(qty if order.side=='BUY' else -qty)
        if signed:o.position_cache[order.instrument_id]=NS(instrument_id=order.instrument_id,quantity=abs(signed),is_long=signed>0,id=str(order.instrument_id)+'-pos')
        else:o.position_cache.pop(order.instrument_id,None)
        order.filled_qty+=qty;order.leaves_qty-=qty;order.is_closed=order.leaves_qty==0
        o.on_order_filled(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id,trade_id=f'{order.client_order_id}-{order.filled_qty}',last_qty=qty))

    def cancel_ack(self,o,order):
        order.is_closed=True
        o.on_order_canceled(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id))

    def holding(self,**changes):
        o=self.owner(**changes);self.bars(o)
        for order in o.sent:self.fill(o,order)
        o.settle();self.assertEqual(o.phase,'holding');return o

    def test_two_distinct_venues_matched_base_opposite_sides(self):
        o=self.owner();self.bars(o)
        self.assertEqual([x.quantity for x in o.sent],[D('.008'),D('.8')])
        self.assertEqual([x.side for x in o.sent],['BUY','SELL'])
        self.assertFalse(any(x.reduce_only for x in o.sent))
        self.assertEqual(o.phase,'opening')

    def test_does_not_send_when_other_venue_bar_is_missing(self):
        o=self.owner();self.bars(o,indexes=(0,));self.assertEqual(o.sent,[])

    def test_reversed_prices_swap_directions(self):
        o=self.owner();a,b=o.config.instrument_ids;o.prices[a],o.prices[b]=o.prices[b],o.prices[a]
        self.bars(o);self.assertEqual([x.side for x in o.sent],['SELL','BUY'])

    def test_low_balance_on_one_venue_cannot_borrow_from_other(self):
        o=self.owner(max_drawdown_fraction=.999);o.equity['BINANCE']=100000;o.equity['OKX']=50
        self.bars(o);self.assertEqual(o.sent,[])

    def test_each_account_current_equity_cap_is_checked(self):
        o=self.owner(max_drawdown_fraction=.99,max_equivalent_leverage=.1)
        o.equity['OKX']=1000;self.bars(o);self.assertEqual(o.sent,[])
        self.assertTrue(o.halted)
        self.assertIn('order_sizing_exposure_limit_exceeded',self.output.getvalue())

    def test_both_minimum_sizes_preflight_before_first_order(self):
        o=self.owner(order_fraction=.000001);self.bars(o);self.assertEqual(o.sent,[])
        self.assertIn('order_size_below_minimum',self.output.getvalue())

    def test_partial_entry_cancels_both_then_closes_only_actual_fill(self):
        o=self.owner();self.bars(o);self.fill(o,o.sent[0],D('.004'))
        self.assertEqual(len(o.canceled),2);self.assertTrue(o.halted)
        for order in list(o.sent):self.cancel_ack(o,order)
        self.bars(o,120,indexes=(0,))
        self.assertEqual(len(o.sent),3);self.assertTrue(o.sent[-1].reduce_only)
        self.assertEqual(o.sent[-1].quantity,D('.004'));self.assertEqual(o.sent[-1].side,'SELL')

    def test_rejected_second_leg_flattens_first_leg(self):
        o=self.owner();self.bars(o);self.fill(o,o.sent[0]);second=o.sent[1];second.is_closed=True
        o.on_order_rejected(NS(client_order_id=second.client_order_id,instrument_id=second.instrument_id))
        self.bars(o,120,indexes=(0,));self.assertEqual(len(o.sent),3)
        self.assertTrue(o.sent[-1].reduce_only);self.assertTrue(o.halted)

    def test_synchronous_first_rejection_does_not_submit_second(self):
        o=self.owner()
        def reject(order,**kw):
            o.sent.append(order);o.orders_cache[order.client_order_id]=order;order.is_closed=True
            o.on_order_rejected(NS(client_order_id=order.client_order_id,instrument_id=order.instrument_id))
        o.submit_order=reject;self.bars(o)
        self.assertEqual(len(o.sent),1);self.assertTrue(o.halted)
        o.settle();self.assertEqual(o.pending(),[])

    def test_convergence_closes_both_actual_positions(self):
        o=self.holding();o.prices[o.config.instrument_ids[1]]=D(60001);self.bars(o,120)
        self.assertEqual(len(o.sent),4)
        self.assertEqual([x.side for x in o.sent[2:]],['SELL','BUY'])
        self.assertTrue(all(x.reduce_only for x in o.sent[2:]))
        for order in o.sent[2:]:self.fill(o,order)
        o.settle();self.assertEqual(o.phase,'flat');self.assertFalse(o.halted)

    def test_widening_halts_and_reduces(self):
        o=self.holding();o.prices[o.config.instrument_ids[1]]=D(60900);self.bars(o,120)
        self.assertTrue(o.halted);self.assertEqual(o.exit_reason,'SPREAD_WIDENED')
        self.assertTrue(all(x.reduce_only for x in o.sent[2:]))

    def test_second_account_drawdown_exits_whole_pair(self):
        o=self.holding();o.equity['OKX']=4000;self.bars(o,120,indexes=(0,))
        self.assertTrue(o.halted);self.assertEqual(len(o.sent),4)

    def test_entry_timeout_cancels_without_assuming_fill(self):
        o=self.owner();self.bars(o);self.bars(o,120,indexes=(0,))
        self.assertEqual(len(o.sent),2);self.assertEqual(len(o.canceled),2)
        self.assertTrue(o.halted)

    def test_exit_rejected_requires_reconciliation(self):
        o=self.holding();o.prices[o.config.instrument_ids[1]]=D(60001);self.bars(o,120)
        order=o.sent[-1];o.on_order_rejected(NS(client_order_id=order.client_order_id,instrument_id=order.instrument_id))
        self.assertTrue(o.uncertain)
        self.bars(o,180);self.assertEqual(len(o.sent),4)

    def test_late_fill_after_terminal_does_not_start_new_pair(self):
        o=self.owner();self.bars(o)
        for order in o.sent:self.cancel_ack(o,order)
        o.settle();self.fill(o,o.sent[0],D('.001'))
        self.assertTrue(o.uncertain)
        self.bars(o,120);self.assertEqual(len(o.sent),2)

    def test_missing_other_market_does_not_block_holding_deadline(self):
        o=self.holding();self.bars(o,240,indexes=(0,))
        self.assertEqual(len(o.sent),4);self.assertEqual(o.exit_reason,'MAX_HOLD_TIME')

    def test_duplicate_bars_and_fills_are_idempotent(self):
        o=self.owner();self.bars(o);self.bars(o);self.assertEqual(len(o.sent),2)
        order=o.sent[0];self.fill(o,order)
        event=NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id,trade_id=f'{order.client_order_id}-{order.filled_qty}',last_qty=order.filled_qty)
        o.on_order_filled(event);self.assertEqual(o.orders[order.client_order_id].filled,order.quantity)

    def test_same_venue_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'DIFFERENT_VENUES'):
            self.owner(instrument_ids=['BTCUSDT-PERP.BINANCE','ETHUSDT-PERP.BINANCE'])

    def test_shortfall_starting_capital_rejected_per_account(self):
        with self.assertRaisesRegex(ValueError,'PER_ACCOUNT_CAPITAL'):
            self.owner(initial_capital=150)

    def test_shutdown_requests_both_venues(self):
        o=self.holding();o.on_stop()
        self.assertEqual(len(o.closed),2);self.assertEqual(o.subscriptions,[])
        self.assertTrue(all(kw['reduce_only'] for _,kw in o.closed))

    def test_discovery_finds_one_strategy_and_config(self):
        discovery=importlib.import_module('algorover_backtest_core.discovery')
        found=discovery.resolve_strategy(PACKAGE.name,strategies_root=PACKAGE.parent)
        self.assertEqual(found.strategy_cls,self.module.CrossVenueSpreadTest)
        self.assertEqual(found.config_cls,self.module.CrossVenueSpreadTestConfig)

    def test_nonmatching_timestamps_do_not_create_pair(self):
        o=self.owner();self.bars(o,60,indexes=(0,));self.bars(o,120,indexes=(1,))
        self.assertEqual(o.sent,[])

    def test_missing_account_equity_blocks_pair(self):
        o=self.owner();del o.equity['OKX'];self.bars(o);self.assertEqual(o.sent,[])

    def test_account_read_failure_still_allows_price_based_exit(self):
        o=self.holding();del o.equity['OKX'];o.prices[o.config.instrument_ids[1]]=D(60001)
        self.bars(o,120);self.assertEqual(len(o.sent),4)
        self.assertTrue(all(x.reduce_only for x in o.sent[2:]))

    def test_cancel_ack_waits_for_missing_fill_callback(self):
        o=self.owner();self.bars(o);first=o.sent[0]
        first.filled_qty=D('.004');first.leaves_qty=D('.004')
        for order in o.sent:self.cancel_ack(o,order)
        self.bars(o,120,indexes=(0,))
        self.assertEqual(len(o.sent),2)
        self.assertFalse(o.orders[first.client_order_id].terminal)

    def test_partial_reduce_continues_until_actual_flat(self):
        o=self.holding();o.prices[o.config.instrument_ids[1]]=D(60001);self.bars(o,120)
        close=o.sent[2];self.fill(o,close,D('.004'));self.cancel_ack(o,close)
        self.fill(o,o.sent[3]);self.bars(o,180,indexes=(0,))
        self.assertEqual(len(o.sent),5);self.assertTrue(o.sent[-1].reduce_only)
        self.assertEqual(o.sent[-1].quantity,D('.004'))

    def test_second_pair_needs_cooldown_after_confirmed_flat(self):
        o=self.holding();o.prices[o.config.instrument_ids[1]]=D(60001);self.bars(o,120)
        for order in o.sent[2:]:self.fill(o,order)
        o.settle();o.prices[o.config.instrument_ids[1]]=D(60300)
        self.bars(o,150);self.assertEqual(len(o.sent),4)
        self.bars(o,180);self.assertEqual(len(o.sent),6)

    def test_stop_before_successful_start_does_not_touch_accounts(self):
        o=self.owner();o.started=False;o.on_stop()
        self.assertEqual(o.closed,[])
