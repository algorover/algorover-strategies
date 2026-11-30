"""Behavioral acceptance for the imported BB Signals V3 runtime contract."""
import ast
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide
from algorover_backtest_core.order_sizing import ExposureSnapshot
from strategies.bb_signals_btc import strategy as m


def fake(**overrides):
    cfg = NS(initial_capital=1000., leverage=1., order_fraction=.1,
             max_total_exposure_fraction=1., max_equivalent_leverage=1.,
             max_hold_bars=168, enable_long=True, enable_short=True,
             rsi_long_min=25., rsi_short_max=75., htf_long_min=30.,
             htf_short_max=70., require_fresh_cross=False)
    obj = NS(config=cfg, portfolio=object(), cache=NS(orders_open=Mock(return_value=[])),
             instrument_id='BTCUSDT-PERP.BINANCE', id='BBSignals-001',
             instrument=NS(multiplier=1., min_quantity=.001, min_notional=5.,
                           make_qty=lambda q, **kw: int(q*1000)/1000),
             _entry_pending=False, _halt_entries=False, _stopping=False,
             _open_position=Mock(return_value=None), _cooling_down=lambda: False,
             _submit_market=Mock(), _exiting=False, _bar_index=200,
             _opened_at_bar=32, _cancel_entry_remainder=Mock(),
             _stop_order_id=None, _exit_order_id=None, _entry_order_id=None,
             log=Mock())
    obj.__dict__.update(overrides)
    obj._order_failed=lambda event: m.BBSignals._order_failed(obj,event)
    obj._entry_quantity=lambda price: m.BBSignals._entry_quantity(obj, price)
    return obj


def sized(obj, snapshot=ExposureSnapshot(1000., 0., 0.), price=100.):
    out=io.StringIO()
    with patch.object(m, 'account_exposure_snapshot', return_value=snapshot), contextlib.redirect_stdout(out):
        quantity=obj._entry_quantity(price)
    line=out.getvalue().strip()
    assert line.startswith('EDGE_EVENT ')
    return quantity, json.loads(line.removeprefix('EDGE_EVENT '))


def test_linear_leverage_and_contract_multiplier():
    obj=fake()
    assert sized(obj)[0] == 1.
    obj.config.leverage=2.; obj.config.max_equivalent_leverage=2.
    assert sized(obj)[0] == 2.
    obj.instrument.multiplier=10.
    assert sized(obj)[0] == .2


@pytest.mark.parametrize('snapshot', [ExposureSnapshot(1000,950,0), ExposureSnapshot(1000,0,950), ExposureSnapshot(50,50,0)])
def test_current_equity_and_exposure_reject_opening(snapshot):
    qty, event=sized(fake(), snapshot)
    assert qty is None
    assert event['schema']=='algorover.runtime-event/v1'
    assert event['error']['code']=='order_sizing_exposure_limit_exceeded'
    assert event['error']['effect']=='known_no_effect'
    assert event['error']['retry_safe'] is False
    assert event['error']['recovery']=='correct_input'


def test_minimum_and_rounding_codes_are_exact():
    obj=fake(); obj.instrument.min_notional=200.
    assert sized(obj)[1]['error']['code']=='order_size_below_minimum'
    obj.instrument.make_qty=Mock(side_effect=ValueError('secret must not be logged'))
    _, event=sized(obj)
    assert event['error']['code']=='order_quantity_invalid'
    assert 'secret' not in json.dumps(event)


def test_unrelated_failure_is_not_relabelled():
    with patch.object(m, 'account_exposure_snapshot', side_effect=RuntimeError('unavailable')):
        with pytest.raises(RuntimeError):
            fake()._entry_quantity(100)


@pytest.mark.parametrize('reason', ['position','pending','cache','halt'])
def test_second_entry_never_submitted(reason):
    obj=fake()
    if reason=='position': obj._open_position.return_value=object()
    if reason=='pending': obj._entry_pending=True
    if reason=='halt': obj._halt_entries=True
    if reason=='cache': obj.cache.orders_open.return_value=[NS(is_reduce_only=False)]
    m.BBSignals._consider_entry(obj,100,{},low_probe=90,high_probe=101)
    obj._submit_market.assert_not_called()


def test_signal_entry_and_rsi_filter():
    obj=fake(); obj._entry_quantity=Mock(return_value=1.)
    levels=dict(channel_lower=50,channel_upper=150,lower=95,upper=110,rsi=40,htf_rsi=45)
    m.BBSignals._consider_entry(obj,100,levels,low_probe=90,high_probe=101)
    obj._submit_market.assert_called_once_with(OrderSide.BUY,1.,reduce_only=False)
    obj=fake(); levels['rsi']=25
    m.BBSignals._consider_entry(obj,100,levels,low_probe=90,high_probe=101)
    obj._submit_market.assert_not_called()


def test_hold_limit_exit_uses_actual_position_without_entry_sizing():
    obj=fake(); obj._entry_quantity=Mock(side_effect=AssertionError('entry sizing used'))
    pos=NS(is_long=True,quantity=.123,id='P-1')
    m.BBSignals._check_target(obj,pos,110,100)
    obj._submit_market.assert_called_once_with(OrderSide.SELL,.123,reduce_only=True,position_id='P-1',track_as_exit=True)


def test_exit_failure_halts_without_retry():
    obj=fake(_exit_order_id='exit',_exiting=True)
    m.BBSignals._order_failed(obj,NS(client_order_id='exit'))
    assert obj._halt_entries and obj._exiting
    m.BBSignals._check_target(obj,NS(is_long=True),90,100)
    obj._submit_market.assert_not_called()


def test_partial_fill_resizes_stop():
    obj=fake(_stop_order_id='stop'); pos=NS(quantity=.4)
    obj.cache.position=Mock(return_value=pos)
    stop=NS(quantity=.2,filled_qty=0.,is_closed=False)
    obj.cache.order=Mock(return_value=stop); obj.modify_order=Mock()
    m.BBSignals.on_position_changed(obj,NS(position_id='p'))
    obj.modify_order.assert_called_once_with(stop,quantity=.4)


def test_unprotected_position_emergency_exit_once():
    obj=fake(); obj._open_position.return_value=NS(is_long=False,quantity=.3,id='p')
    m.BBSignals._abandon_unprotected(obj,'stop unavailable')
    m.BBSignals._abandon_unprotected(obj,'stop unavailable')
    assert obj._halt_entries
    obj._submit_market.assert_called_once_with(OrderSide.BUY,.3,reduce_only=True,position_id='p',track_as_exit=True)


def test_wilder_provisional_does_not_commit():
    state=m._WilderState(3)
    for v in [1,2,3]: state.commit(v)
    assert state.value==2
    assert state.provisional(5)==3
    assert state.value==2
    rsi=m._WilderRSI(2)
    for v in [10,12,11]: rsi.commit(v)
    assert rsi.provisional(12)==80
    assert rsi.prev_close==11


def test_population_close_bands():
    obj=NS(config=NS(band_period=3,channel_period=3,channel_atr_period=1,channel_warmup_multiple=1,
                     band_sigma=3,channel_atr_mult=5,stop_atr_mult=1.5),
           _closes=[1.,2.],_channel_closes=[1.,2.],_bar_index=10,
           _channel_atr=NS(provisional=lambda h,l: 2.),_stop_atr=NS(provisional=lambda h,l: 1.),
           _rsi=NS(provisional=lambda c: 50.),_htf_rsi=NS(provisional=lambda ts,c: 50.))
    levels=m.BBSignals._levels(obj,100,0,3,0)
    assert levels['middle']==2
    assert levels['upper']==pytest.approx(2+3*(2/3)**.5)
    assert levels['stop_distance']==1.5


def test_static_every_sizing_call_passes_exposure():
    tree=ast.parse(Path(m.__file__).read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='capital_fraction_decision']
    assert calls
    for call in calls:
        assert {'current_equity','current_gross_exposure','reserved_open_order_exposure'} <= {k.arg for k in call.keywords}


def test_bar_fresh_cross_uses_previous_bar_and_ticks_suppress_duplicate_decision():
    levels=dict(lower=95,upper=110)
    obj=NS(bar_type='bar',instrument=object(),_bar_index=10,_pierced_low=False,_pierced_high=False,
           _levels=lambda *args: levels,_channel_atr=Mock(),_stop_atr=Mock(),_rsi=Mock(),_htf_rsi=Mock(),
           _closes=[],_channel_closes=[],_ticks_this_bar=0)
    seen=[]
    obj._decide=lambda *args,**kwargs: seen.append(obj._pierced_low)
    bar=NS(bar_type='bar',high=102,low=90,close=100,ts_event=100)
    m.BBSignals.on_bar(obj,bar)
    assert seen==[False] and obj._pierced_low
    obj._ticks_this_bar=1
    m.BBSignals.on_bar(obj,bar)
    assert seen==[False]


def test_reset_clears_halts_pending_orders_and_indicators():
    from nautilus_trader.model.identifiers import InstrumentId
    from nautilus_trader.model.data import BarType
    cfg=m.BBSignalsConfig(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),
                         bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL'),
                         initial_capital=1000,order_fraction=.1)
    obj=m.BBSignals(cfg)
    obj._halt_entries=True;obj._entry_pending=True;obj._closes.append(12)
    obj.on_reset()
    assert not obj._halt_entries and not obj._entry_pending and not obj._closes
    assert obj._entry_order_id is None and obj._stop_order_id is None


def test_stop_cancellation_during_shutdown_does_not_duplicate_close():
    obj=fake(_stopping=True,_stop_order_id='stop')
    obj._abandon_unprotected=lambda reason: m.BBSignals._abandon_unprotected(obj,reason)
    m.BBSignals.on_order_canceled(obj,NS(client_order_id='stop'))
    obj._submit_market.assert_not_called()


def test_preset_envelope_rejects_a_second_default_opening():
    cfg=json.loads((Path(m.__file__).parent/'configs/default.json').read_text())['strategy']
    obj=fake(); obj.config=NS(**cfg)
    qty,event=sized(obj,ExposureSnapshot(100000,100000 * cfg["max_equivalent_leverage"],0),price=100000)
    assert qty is None and event['error']['code']=='order_sizing_exposure_limit_exceeded'
    qty,event=sized(obj,ExposureSnapshot(100000,0,100000 * cfg["max_equivalent_leverage"]),price=100000)
    assert qty is None and event['error']['code']=='order_sizing_exposure_limit_exceeded'
    assert sized(obj,ExposureSnapshot(100000,0,0),price=100000)[0]==.1


def test_missing_runtime_facade_fails_closed_with_typed_event():
    obj=fake(portfolio=None,cache=None)
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):
        assert obj._entry_quantity(100) is None
    event=json.loads(stream.getvalue().removeprefix('EDGE_EVENT '))
    assert event['error']['code']=='order_sizing_invalid_exposure_limit'


def test_partial_stop_fill_keeps_remaining_position_fully_protected():
    obj=fake(_stop_order_id='stop')
    obj.cache.position=Mock(return_value=NS(quantity=.6))
    stop=NS(quantity=1.,filled_qty=.4,is_closed=False)
    obj.cache.order=Mock(return_value=stop);obj.modify_order=Mock()
    m.BBSignals.on_position_changed(obj,NS(position_id='p'))
    obj.modify_order.assert_not_called()


@pytest.mark.parametrize('quantity,filled,position_qty', [(1.,0.,.6),(1.,.4,.6)])
def test_stop_modify_rejected_preserves_existing_sufficient_protection(quantity,filled,position_qty):
    obj=fake(_stop_order_id='stop')
    obj.cache.order=Mock(return_value=NS(quantity=quantity,filled_qty=filled,leaves_qty=quantity-filled,is_closed=False))
    obj._open_position.return_value=NS(quantity=position_qty)
    obj._abandon_unprotected=Mock()
    obj.modify_order=Mock()
    m.BBSignals.on_order_modify_rejected(obj,NS(client_order_id='stop'))
    obj._abandon_unprotected.assert_not_called()
    obj._submit_market.assert_not_called()
    obj.modify_order.assert_not_called()
    assert obj._stop_order_id=='stop' and not obj._halt_entries and not obj._exiting


@pytest.mark.parametrize('stop', [None,NS(quantity=1.,filled_qty=0.,is_closed=True),NS(quantity=1.,filled_qty=.5,leaves_qty=.5,is_closed=False)])
def test_stop_modify_rejected_without_full_coverage_uses_emergency_exit(stop):
    obj=fake(_stop_order_id='stop')
    obj.cache.order=Mock(return_value=stop)
    obj._open_position.return_value=NS(quantity=.6,is_long=True,id='p')
    obj._abandon_unprotected=lambda reason: m.BBSignals._abandon_unprotected(obj,reason)
    m.BBSignals.on_order_modify_rejected(obj,NS(client_order_id='stop'))
    assert obj._halt_entries
    obj._submit_market.assert_called_once_with(OrderSide.SELL,.6,reduce_only=True,position_id='p',track_as_exit=True)


def test_stop_modify_rejected_ignores_stale_order_and_flat_position():
    obj=fake(_stop_order_id='stop');obj.cache.order=Mock()
    obj._abandon_unprotected=Mock()
    m.BBSignals.on_order_modify_rejected(obj,NS(client_order_id='old-stop'))
    obj.cache.order.assert_not_called()
    m.BBSignals.on_order_modify_rejected(obj,NS(client_order_id='stop'))
    obj._abandon_unprotected.assert_not_called()


def test_initial_stop_rejection_still_uses_emergency_exit():
    obj=fake(_stop_order_id='stop');obj._abandon_unprotected=Mock()
    m.BBSignals.on_order_rejected(obj,NS(client_order_id='stop'))
    obj._abandon_unprotected.assert_called_once_with('venue rejected the stop')
