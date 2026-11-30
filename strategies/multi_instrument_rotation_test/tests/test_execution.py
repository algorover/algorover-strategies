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
class MultiExecutionTests(unittest.TestCase):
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
        cls.module = importlib.import_module('strategies.multi_instrument_rotation_test.strategy')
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
        values = json.loads((PACKAGE / 'configs/default.json').read_text())['strategy']
        values.update(changes)
        values['instrument_ids'] = tuple(Ident(i) for i in values['instrument_ids'])
        values['bar_types'] = tuple(Bars(i) for i in values['bar_types'])
        owner = self.module.MultiInstrumentRotationTest(NS(**values))
        owner.now = 60 * 10**9
        owner.equity = 10000
        owner.prices, owner.orders, owner.positions_state = {}, {}, {}
        owner.sent, owner.canceled, owner.closed, owner.subscriptions = [], [], [], []
        instruments = {}
        for ident, multiplier, step, price in zip(values['instrument_ids'], ('1','.01','.1'), ('.001','.1','1'), ('60000','3000','150')):
            instruments[ident] = NS(multiplier=D(multiplier),size_increment=D(step),size_precision=max(0,-D(step).as_tuple().exponent),
                min_quantity=D(step),min_notional=NS(as_decimal=lambda:D('5')),is_inverse=False,
                quote_currency='USDT',settlement_currency='USDT',get_settlement_currency=lambda:'USDT',taker_fee=D('.0005'))
            owner.prices[ident] = D(price)
        owner.instruments = instruments
        owner.cache = NS(instrument=lambda i:instruments.get(i), price=lambda i,t:owner.prices.get(i),
            positions_open=lambda instrument_id=None:[p for p in owner.positions_state.values() if instrument_id is None or p.instrument_id==instrument_id],
            orders_open=lambda:[o for o in owner.orders.values() if not o.is_closed],orders_inflight=lambda:[],order=lambda i:owner.orders.get(i))
        owner.portfolio = NS(equity=lambda **kw:{'USDT':owner.equity})
        owner.clock = NS(timestamp_ns=lambda:owner.now)
        def factory(ident,side,quantity,**kw):
            key=f'o{len(owner.sent)+1}'
            return NS(client_order_id=key,instrument_id=ident,side=side,quantity=quantity,leaves_qty=quantity,
                      filled_qty=D(0),is_closed=False,ts_init=owner.now,**kw)
        owner.order_factory = NS(market=factory)
        def submit(order,**kw):
            owner.sent.append(order);owner.orders[order.client_order_id]=order
        owner.submit_order=submit
        owner.cancel_order=lambda o:owner.canceled.append(o)
        owner.subscribe_bars=lambda b:owner.subscriptions.append(b)
        owner.unsubscribe_bars=lambda b:owner.subscriptions.remove(b)
        owner.cancel_all_orders=lambda i:None
        owner.close_all_positions=lambda i,**kw:owner.closed.append((i,kw))
        owner.on_start()
        return owner

    def bars(self, owner, seconds=60, indexes=(0,1,2)):
        owner.now=seconds*10**9
        for index in indexes:
            ident=owner.config.instrument_ids[index]
            owner.on_bar(NS(bar_type=owner.config.bar_types[index],ts_event=owner.now,close=owner.prices[ident]))

    def fill(self, owner, order, qty=None):
        qty=qty or order.leaves_qty
        price=owner.prices[order.instrument_id]
        previous=owner.positions_state.get(order.instrument_id)
        quantity=(previous.quantity if previous else D(0))+(qty if order.side=='BUY' else -qty)
        if quantity:
            owner.positions_state[order.instrument_id]=NS(instrument_id=order.instrument_id,quantity=quantity,is_long=True,id=str(order.instrument_id)+'-pos')
        else:
            owner.positions_state.pop(order.instrument_id,None)
        order.filled_qty+=qty;order.leaves_qty-=qty;order.is_closed=order.leaves_qty==0
        owner.on_order_filled(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id,
            trade_id=f'{order.client_order_id}-{order.filled_qty}',last_qty=qty,last_px=price,
            commission=NS(currency='USDT',as_decimal=lambda:D(0)),ts_event=owner.now))
        owner.legs[order.instrument_id].settle_terminals()

    def warm(self, owner):
        self.bars(owner,60);self.bars(owner,120)
        owner.prices[owner.config.instrument_ids[0]]*=D('1.001')
        self.bars(owner,180)

    def test_only_positive_winner_opens_after_three_bars(self):
        o=self.owner();self.bars(o,60);self.bars(o,120)
        self.assertEqual(o.sent,[])
        o.prices[o.config.instrument_ids[0]]*=D('1.001');self.bars(o,180)
        self.assertEqual(len(o.sent),1)
        self.assertEqual(o.sent[0].instrument_id,o.config.instrument_ids[0])
        self.assertEqual(o.sent[0].quantity,D('.003'))
        self.assertEqual(o.legs[o.selected].model.settings.base_notional,200)

    def test_flat_or_negative_market_stays_in_cash(self):
        o=self.owner()
        for seconds in (60,120,180,240):
            for ident in o.prices:o.prices[ident]*=D('.999')
            self.bars(o,seconds)
        self.assertIsNone(o.selected);self.assertEqual(o.sent,[])

    def test_rotation_waits_for_confirmed_exit_then_opens_new_winner(self):
        o=self.owner();self.warm(o);self.fill(o,o.sent[0])
        o.prices[o.config.instrument_ids[1]]*=D('1.002')
        self.bars(o,240)
        self.assertEqual(len(o.sent),2);self.assertTrue(o.sent[1].reduce_only)
        self.assertEqual(o.sent[1].instrument_id,o.config.instrument_ids[0])
        self.fill(o,o.sent[1]);self.bars(o,300)
        self.assertEqual(len(o.sent),3);self.assertFalse(o.sent[2].reduce_only)
        self.assertEqual(o.sent[2].instrument_id,o.config.instrument_ids[1])
        self.assertEqual(o.sent[2].quantity,D('6.6'))

    def test_rotation_cancels_pending_old_winner_before_switch(self):
        o=self.owner();self.warm(o)
        o.prices[o.config.instrument_ids[1]]*=D('1.002');self.bars(o,240)
        self.assertEqual(o.canceled,[o.sent[0]]);self.assertEqual(len(o.sent),1)

    def test_partial_fill_routes_and_cancel_affects_only_its_symbol(self):
        o=self.owner();self.warm(o);order=o.sent[0];self.fill(o,order,D('.001'))
        self.assertEqual(o.legs[order.instrument_id].model.position,D('.001'))
        self.assertEqual(o.legs[o.config.instrument_ids[1]].model.position,0)
        self.assertEqual(o.canceled,[order])
        order.is_closed=True
        o.on_order_canceled(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id))
        o.legs[order.instrument_id].settle_terminals()
        self.assertIsNone(o.legs[order.instrument_id].model.pending)

    def test_three_entries_then_wait_for_exit(self):
        o=self.owner();self.warm(o);self.fill(o,o.sent[0])
        for seconds in (240,300,360):
            o.prices[o.config.instrument_ids[0]]*=D('1.0001');self.bars(o,seconds)
            for order in list(o.sent):
                if not order.is_closed:self.fill(o,order)
        self.assertEqual(len(o.sent),3)
        self.assertEqual(o.legs[o.selected].model.layers_filled,3)

    def test_shared_position_exposure_prevents_second_entry(self):
        o=self.owner(max_equivalent_leverage=.025);self.warm(o);self.fill(o,o.sent[0])
        o.prices[o.selected]*=D('1.0001');self.bars(o,240)
        self.assertEqual(len(o.sent),1)
        self.assertIn('order_sizing_exposure_limit_exceeded',self.output.getvalue())

    def test_snapshot_sums_each_instruments_own_price_and_multiplier(self):
        o=self.owner()
        for ident,qty in zip(o.config.instrument_ids,('0.001','2','3')):
            o.positions_state[ident]=NS(instrument_id=ident,quantity=D(qty),is_long=True,id=str(ident))
        self.assertEqual(o.exposure_snapshot().current_gross_exposure,165)
        del o.prices[o.config.instrument_ids[1]]
        with self.assertRaises(self.sizing.OrderSizingError):o.exposure_snapshot()

    def test_runtime_reservation_before_cache_admission_is_counted(self):
        o=self.owner();self.warm(o);first=o.sent[0]
        command=type('SubmitOrder',(),{})();command.order=first
        self.gate.reserve_approved_opening_orders(o.cache,command)
        del o.orders[first.client_order_id]
        self.assertAlmostEqual(o.exposure_snapshot().reserved_open_order_exposure,180.18)
        self.gate.release_exposure_hard_gate(None,o.cache)

    def test_drawdown_exits_winner_and_halts_whole_strategy(self):
        o=self.owner();self.warm(o);self.fill(o,o.sent[0])
        o.equity=9000;self.bars(o,240)
        self.assertTrue(o.account_halted);self.assertEqual(len(o.sent),2)
        self.assertTrue(o.sent[-1].reduce_only);self.fill(o,o.sent[-1])
        self.bars(o,300);self.assertEqual(len(o.sent),2)

    def test_drawdown_cancels_pending_opening(self):
        o=self.owner();self.warm(o);o.equity=9000;self.bars(o,240)
        self.assertEqual(len(o.canceled),1);self.assertEqual(len(o.sent),1)

    def test_lower_equity_reduces_capacity(self):
        o=self.owner(max_equivalent_leverage=.03,max_drawdown_fraction=.9)
        o.equity=5000;self.warm(o);self.assertEqual(o.sent,[])

    def test_minimum_balance_and_minimum_order(self):
        o=self.owner();o.equity=50;self.warm(o);self.assertEqual(o.sent,[])
        o=self.owner(order_fraction=.000001);self.warm(o);self.assertEqual(o.sent,[])
        self.assertIn('order_size_below_minimum',self.output.getvalue())
        with self.assertRaisesRegex(ValueError,'INITIAL_CAPITAL_BELOW'):self.owner(initial_capital=50)

    def test_single_venue_and_unique_ids_enforced(self):
        with self.assertRaisesRegex(ValueError,'SINGLE_VENUE'):
            self.owner(instrument_ids=['BTCUSDT-PERP.BINANCE','ETH-USDT-SWAP.OKX','SOLUSDT-PERP.BINANCE'])
        with self.assertRaisesRegex(ValueError,'UNIQUE_MATCHING'):
            self.owner(instrument_ids=['BTCUSDT-PERP.BINANCE']*3)

    def test_rejection_blocks_further_entry_on_that_instrument(self):
        o=self.owner();self.warm(o);order=o.sent[0];order.is_closed=True
        o.on_order_rejected(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id))
        self.assertTrue(o.legs[order.instrument_id].model.entries_blocked)

    def test_cancel_uncertainty_blocks_whole_basket(self):
        o=self.owner();self.warm(o);order=o.sent[0]
        o.on_order_cancel_rejected(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id))
        self.assertFalse(o.can_open(o.selected))

    def test_stale_other_symbol_does_not_block_price_stop(self):
        o=self.owner();self.warm(o);self.fill(o,o.sent[0])
        o.prices[o.selected]*=D('.98');self.bars(o,301,indexes=(0,))
        self.assertEqual(len(o.sent),2);self.assertTrue(o.sent[-1].reduce_only)

    def test_no_orders_on_duplicate_bars(self):
        o=self.owner();self.warm(o);self.bars(o,180);self.assertEqual(len(o.sent),1)

    def test_take_profit_exits_and_allows_later_reentry(self):
        o=self.owner();self.warm(o);self.fill(o,o.sent[0])
        o.prices[o.selected]*=D('1.004');self.bars(o,240)
        self.assertTrue(o.sent[-1].reduce_only);self.fill(o,o.sent[-1])
        self.bars(o,300);self.assertEqual(len(o.sent),3);self.assertFalse(o.sent[-1].reduce_only)

    def test_holding_timeout_exits_without_other_market_data(self):
        o=self.owner();self.warm(o);self.fill(o,o.sent[0]);self.bars(o,480,indexes=(0,))
        self.assertEqual(len(o.sent),2);self.assertTrue(o.sent[-1].reduce_only)

    def test_shutdown_covers_every_instrument(self):
        o=self.owner();o.on_stop()
        self.assertEqual(len(o.closed),3);self.assertEqual(o.subscriptions,[])
        self.assertTrue(all(kw['reduce_only'] for _,kw in o.closed))

    def test_repository_discovery_finds_one_strategy_and_config(self):
        discovery=importlib.import_module('algorover_backtest_core.discovery')
        found=discovery.resolve_strategy(PACKAGE.name,strategies_root=PACKAGE.parent)
        self.assertEqual(found.strategy_cls,self.module.MultiInstrumentRotationTest)
        self.assertEqual(found.config_cls,self.module.MultiInstrumentRotationTestConfig)

    def test_nonconsecutive_windows_do_not_create_new_rankings(self):
        o=self.owner();self.bars(o,60);self.bars(o,180)
        o.prices[o.config.instrument_ids[0]]*=D('1.001');self.bars(o,240)
        self.assertEqual(o.sent,[])
        self.bars(o,300)
        self.assertEqual(len(o.sent),1)

    def test_late_fill_after_cancel_blocks_new_winner(self):
        o=self.owner();self.warm(o);order=o.sent[0];order.is_closed=True
        o.on_order_canceled(NS(instrument_id=order.instrument_id,client_order_id=order.client_order_id))
        o.legs[order.instrument_id].settle_terminals()
        self.fill(o,order,D('.001'))
        self.assertTrue(o.legs[order.instrument_id].execution_uncertain)
        self.assertFalse(o.can_open(o.selected))
