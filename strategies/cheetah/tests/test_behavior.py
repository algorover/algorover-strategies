"""Source-only callbacks; transport doubles are installed by the explicit runner."""
import contextlib
from datetime import datetime, timezone
from decimal import Decimal as D
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import LiquiditySide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity as Q, Price
from nautilus_trader.trading.strategy import Strategy
from strategies.cheetah.strategy import Cheetah, CheetahConfig
from strategies.cheetah.sizing import opening_quantity

PACKAGE=Path(__file__).resolve().parents[1]


@unittest.skipUnless(getattr(Strategy, '__offline__', False), 'Use the explicit offline transport runner')
class BehaviorTests(unittest.TestCase):
    def setUp(self):
        self.output=io.StringIO()
        self.redirect=contextlib.redirect_stdout(self.output)
        self.redirect.__enter__();self.addCleanup(self.redirect.__exit__,None,None,None)

    def owner(self, **changes):
        v=json.loads((PACKAGE/'configs/default.json').read_text())['strategy'];v.update(changes)
        cfg=CheetahConfig.parse(json.dumps(v).encode());o=Cheetah(cfg)
        o.equity=10000.;o.mark=100.;o.orders={};o.positions=[];o.sent=[];o.closed=[];o.canceled=[]
        o.instrument=NS(multiplier=D(1),size_increment=Q('.1'),min_quantity=Q('.1'),max_quantity=None,
            min_notional=Q('5'),is_inverse=False,quote_currency='USDT',get_settlement_currency=lambda:'USDT',
            maker_fee=D('-.0001'),taker_fee=D('0'),price_increment=Price('.01'),price_precision=2,
            make_qty=lambda x,**kw:Q(str(x)),make_price=lambda x:Price(str(x)))
        o.cache=NS(instrument=lambda i:o.instrument,price=lambda i,t:o.mark,
            positions_open=lambda **kw:o.positions,orders_open=lambda **kw:[x for x in o.orders.values() if not x.is_closed],
            orders_inflight=lambda **kw:[],order=lambda i:o.orders.get(i),quote_tick=lambda i:None)
        o.portfolio=NS(equity=lambda **kw:{'USDT':o.equity},net_position=lambda i:sum(x.signed_qty for x in o.positions))
        o.clock=NS(timer_names=set(),timestamp_ns=lambda:10**12,utc_now=lambda:datetime(2026,1,1,tzinfo=timezone.utc))
        o.clock.cancel_timer=lambda name:o.clock.timer_names.discard(name)
        o.clock.set_time_alert=lambda name,*a,**kw:o.clock.timer_names.add(name)
        def factory(typ, **kw):
            return NS(client_order_id=f'o{len(o.sent)}',order_type=typ,filled_qty=Q(0),leaves_qty=kw['quantity'],
                is_closed=False,is_open=True,is_inflight=False,**kw)
        o.order_factory=NS(limit=lambda **kw:factory(OrderType.LIMIT,**kw),market=lambda **kw:factory(OrderType.MARKET,**kw),
            stop_market=lambda **kw:factory(OrderType.MARKET,**kw),market_if_touched=lambda **kw:factory(OrderType.MARKET,**kw))
        def submit(order):o.sent.append(order);o.orders[order.client_order_id]=order
        o.submit_order=submit;o.cancel_order=lambda order:o.canceled.append(order)
        o.cancel_all_orders=MagicMock();o.close_all_positions=lambda *a,**kw:o.closed.append(kw)
        for name in ('subscribe_quote_ticks','unsubscribe_quote_ticks','subscribe_bars','unsubscribe_bars','request_bars','request_aggregated_bars'):
            setattr(o,name,MagicMock())
        o.stop=MagicMock();o._live_price=o.mark
        return o

    def position(self,o,quantity):
        o.positions=[NS(instrument_id=o.config.instrument_id,signed_qty=float(quantity),quantity=Q(str(abs(quantity))),avg_px_open=100.)] if quantity else []

    def test_streamed_bars_start_without_history_callback(self):
        for signal, count in (("momentum", 4), ("ema", 21), ("trend", 24)):
            with self.subTest(signal=signal):
                owner = self.owner(signal=signal)
                owner._act = MagicMock()
                owner._check_equity = MagicMock(return_value=False)
                bar_type = owner.config.bar_type
                for index in range(count - 1):
                    owner.on_bar(NS(bar_type=bar_type, close=Price(str(100 + index))))
                self.assertFalse(owner._decided)
                owner._act.assert_not_called()
                owner.on_bar(NS(bar_type=bar_type, close=Price(str(100 + count))))
                self.assertFalse(owner._history_loaded)
                self.assertTrue(owner._decided)
                owner._act.assert_called_once()

    def test_empty_history_callback_does_not_skip_warmup(self):
        owner = self.owner()
        owner._act = MagicMock()
        owner._on_history_loaded(None)
        self.assertTrue(owner._history_loaded)
        self.assertFalse(owner._decided)
        owner._act.assert_not_called()

    def test_equity_uses_instrument_currency_object(self):
        from unittest.mock import patch
        owner = self.owner()
        currency = object()
        owner.instrument.get_settlement_currency = lambda: currency
        with patch("strategies.cheetah.strategy.account_equity", return_value=10000) as read:
            self.assertEqual(owner._equity(100), 10000)
        read.assert_called_once_with(owner.portfolio, currency=currency,
                                     venue=owner.config.instrument_id.venue)

    def test_all_three_signals_and_directions(self):
        for signal in ('momentum','ema','trend'):
            o=self.owner(signal=signal)
            for x in range(100,140):o._update_signal(float(x))
            self.assertEqual(o._regime,1)
            for x in range(140,60,-1):o._update_signal(float(x))
            self.assertEqual(o._regime,-1)

    def test_neutral_band_hold_and_flat(self):
        for mode,expected in [('hold',1),('flat',0)]:
            o=self.owner(band_mode=mode)
            for _ in range(4):o._update_signal(100.)
            o._regime=1;o._update_signal(100.)
            self.assertEqual(o._regime,expected)

    def test_direction_filter(self):
        o=self.owner(allow_short=False);o._regime=-1;self.assertEqual(o._target_side(),0)

    def test_quantity_scales_with_current_equity(self):
        o=self.owner();o.equity=20000
        self.assertEqual(opening_quantity(o,100),Q(20))
        o.equity=5000;self.assertEqual(opening_quantity(o,100),Q(5))

    def test_leverage_scales_quantity(self):
        a=self.owner();b=self.owner(leverage=2,max_equivalent_leverage=2)
        self.assertEqual(opening_quantity(b,100),2*opening_quantity(a,100))

    def test_multiplier_and_nondecimal_step_floor(self):
        o=self.owner();o.instrument.multiplier=D('.01');o.instrument.size_increment=Q('3')
        self.assertEqual(opening_quantity(o,101),Q('990'))

    def test_equity_loss_shrinks_opening(self):
        o=self.owner();o.equity=500
        self.assertEqual(opening_quantity(o,100),Q('0.5'))

    def test_existing_position_blocks_second_opening(self):
        o=self.owner(max_equivalent_leverage=.15);self.position(o,10)
        self.assertIsNone(opening_quantity(o,100))

    def test_reserved_opening_blocks_second_order(self):
        o=self.owner(max_equivalent_leverage=.15,entry_post_only_seconds=0);o._open(1,100)
        self.assertEqual(len(o.sent),1);self.assertIsNone(opening_quantity(o,100))

    def test_minimum_rejection_code(self):
        o=self.owner(order_fraction=.00001);self.assertIsNone(opening_quantity(o,100))
        self.assertIn('order_size_below_minimum',self.output.getvalue())

    def test_invalid_rounding_is_not_minimum(self):
        o=self.owner();o.instrument.size_increment=Q(0);self.assertIsNone(opening_quantity(o,100))
        self.assertIn('order_quantity_invalid',self.output.getvalue())

    def test_real_zero_and_rebate_fees(self):
        o=self.owner();self.assertEqual(o._fee_rate(maker=False),0);self.assertEqual(o._fee_rate(maker=True),-.0001)

    def test_equity_stop_cancels_and_closes_reduce_only(self):
        o=self.owner();o._baseline=10000;o._target_equity=10200;o.equity=9499;self.position(o,1)
        self.assertTrue(o._check_equity(force=True));self.assertTrue(o._halted)
        self.assertEqual(o.closed,[{'reduce_only':True}]);o.cancel_all_orders.assert_called_once()

    def test_profit_and_time_exit_halt(self):
        for reason in ('profit','time'):
            o=self.owner();self.position(o,1);o._target_equity=10200;o._baseline=10000;o.equity=10201
            if reason=='profit':o._check_equity(force=True)
            else:o._on_time_limit(None)
            self.assertTrue(o._halted);self.assertEqual(o.closed,[{'reduce_only':True}])

    def test_minimum_balance_gates_starting_config(self):
        with self.assertRaises(ValueError):self.owner(initial_capital=99)

    def test_start_rejects_preexisting_position_without_closing(self):
        o=self.owner();self.position(o,1);o.on_start();o.on_stop()
        o.stop.assert_called_once();self.assertEqual(o.closed,[]);o.cancel_all_orders.assert_not_called()

    def test_inverse_rejected(self):
        o=self.owner();o.instrument.is_inverse=True;o.on_start();o.stop.assert_called_once()

    def test_stop_guards_late_entry_fill(self):
        o=self.owner(entry_post_only_seconds=0);o._open(1,100);o._halted=True;self.position(o,1)
        order=o.sent[0]
        event=NS(instrument_id=o.config.instrument_id,client_order_id=order.client_order_id,trade_id='f1',last_qty=Q(1),last_px=Price(100),liquidity_side=LiquiditySide.TAKER,commission=None)
        o.on_order_filled(event);self.assertEqual(o.closed,[{'reduce_only':True}])

    def test_deadline_waits_for_cancel_then_rechecks_capacity(self):
        o=self.owner();o._open(1,100);first=o.sent[0];o._on_entry_deadline(None)
        self.assertEqual(o.canceled,[first]);self.assertEqual(len(o.sent),1)
        first.is_closed=True;first.is_open=False;o.equity=500
        snapshot = NS(current_equity=o.equity, current_gross_exposure=o.equity * o.config.max_equivalent_leverage, reserved_open_order_exposure=0.0)
        with patch("strategies.cheetah.sizing.account_exposure_snapshot", return_value=snapshot):
            o.on_order_canceled(NS(client_order_id=first.client_order_id))
        self.assertEqual(len(o.sent),1);self.assertTrue(o._halted)

    def test_partial_entry_waits_for_position_event_before_residual(self):
        o=self.owner();o._open(1,100);first=o.sent[0];first.is_closed=True;first.is_open=False;first.filled_qty=Q(2)
        event=NS(instrument_id=o.config.instrument_id,client_order_id=first.client_order_id,trade_id='f1',last_qty=Q(2),last_px=Price(100),liquidity_side=LiquiditySide.TAKER,commission=None)
        o.on_order_filled(event);self.assertEqual(len(o.sent),1)
        o._entry_deadline_passed=True;self.position(o,2);o.on_position_opened(NS(instrument_id=o.config.instrument_id))
        self.assertEqual(len(o.sent),2);self.assertEqual(o.sent[1].quantity,Q(8))
        o.on_order_filled(event);self.assertEqual(o._entry_filled,D(2))

    def test_rejection_does_not_retry(self):
        o=self.owner();o._open(1,100);o.on_order_rejected(NS(client_order_id=o.sent[0].client_order_id,reason='secret-value'))
        self.assertTrue(o._halted);self.assertEqual(len(o.sent),1)
        self.assertNotIn('secret-value',str(o.log.mock_calls))

    def test_stop_out_is_not_reopened_when_direction_unlocked(self):
        o=self.owner(lock_direction=False);o._exit_reason='stop-out'
        o.on_position_closed(NS(instrument_id=o.config.instrument_id));self.assertTrue(o._halted)

    def test_price_for_equity_includes_multiplier_size_and_fees(self):
        for direction in (-1,1):
            price=Cheetah._price_for_equity(10100,direction,.1,10000,10000,1,.001)
            final=10000-1+direction*.1*(price-10000)-.1*price*.001
            self.assertAlmostEqual(final,10100)

    def test_terminal_ack_with_unreceived_fill_never_replaces(self):
        o=self.owner();o._open(1,100);first=o.sent[0]
        first.is_closed=True;first.is_open=False;first.filled_qty=Q(2)
        o._entry_deadline_passed=True
        o.on_order_canceled(NS(client_order_id=first.client_order_id))
        self.assertEqual(len(o.sent),1)

    def test_full_fill_installs_reduce_only_protection_after_position_sync(self):
        o=self.owner(entry_post_only_seconds=0);o._baseline=10000;o._target_equity=10200
        o._open(1,100);first=o.sent[0];first.is_closed=True;first.is_open=False;first.filled_qty=Q(10)
        event=NS(instrument_id=o.config.instrument_id,client_order_id=first.client_order_id,trade_id='full',last_qty=Q(10),last_px=Price(100),liquidity_side=LiquiditySide.TAKER,commission=None)
        o.on_order_filled(event);self.assertEqual(len(o.sent),1)
        self.position(o,10);o.on_position_opened(NS(instrument_id=o.config.instrument_id))
        self.assertTrue(o._entry_complete);self.assertEqual(len(o.sent),3)
        self.assertTrue(all(order.reduce_only for order in o.sent[1:]))
        self.assertTrue(all(order.quantity==Q(10) for order in o.sent[1:]))
