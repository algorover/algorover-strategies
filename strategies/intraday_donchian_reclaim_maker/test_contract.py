"""Offline regression tests for imported maker strategy contracts."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from algorover_backtest_core.discovery import instantiate_config_class

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(ROOT.name + '_strategy_test', ROOT / 'strategy.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
Class = getattr(m, 'IntradayKeltnerMakerReversion', None) or m.IntradayDonchianReclaimMaker
Config = getattr(m, 'IntradayKeltnerMakerReversionConfig', None) or m.IntradayDonchianReclaimMakerConfig


def config(**changes):
    values = json.loads((ROOT / 'configs/default.json').read_text())['strategy']
    values.update(changes)
    return instantiate_config_class(Config, values)


def harness(**changes):
    h = SimpleNamespace(config=config(), id='test', _opening_pending=False, _exit_pending=False,
                        _faulted=False, _cancel_retry=False, _entry_atr=2, _entry_age=0, _hold=0,
                        positions=[], orders=[], inflight=[], submitted=[], canceled=[], closed=[])
    h.instrument = SimpleNamespace(make_price=lambda n: round(n, 2), make_qty=lambda n, **kw: int(n*1000)/1000,
                                   multiplier=1, min_quantity=0.001, min_notional=1)
    h.cache = SimpleNamespace(positions_open=lambda **kw: h.positions, orders_open=lambda **kw: h.orders,
                             orders_inflight=lambda **kw: h.inflight)
    h.portfolio = SimpleNamespace(is_net_long=lambda _: True)
    h.order_factory = SimpleNamespace(limit=lambda **kw: kw)
    h.submit_order = h.submitted.append
    h.cancel_all_orders = lambda i: h.canceled.append(i)
    h.close_all_positions = lambda i, **kw: h.closed.append(kw)
    for name in ['_pending','_working_orders','_positions','_close','_enter']:
        setattr(h, name, lambda *a, _name=name, **kw: getattr(Class, _name)(h,*a,**kw))
    h.__dict__.update(changes)
    return h


def test_default_external_feed_and_internal_signal_are_same_completed_bars():
    s = Class(config())
    assert s.signal_bar_type == s.config.bar_type
    assert s.composite_bar_type is None


def test_finer_external_feed_uses_internal_composite():
    c = config()
    s = Class(config(bar_type=f'{c.instrument_id}-1-MINUTE-LAST-EXTERNAL'))
    assert s.signal_bar_type.is_internally_aggregated()
    assert '@1-MINUTE-EXTERNAL' in str(s.composite_bar_type)


@pytest.mark.parametrize('changes',[
    {'signal_bar_spec':'4-MINUTE-LAST-INTERNAL'},
    {'signal_bar_spec':'6-MINUTE-LAST-EXTERNAL'},
    {'signal_bar_spec':'3-MINUTE-MID-INTERNAL'},
    {'bar_type':'BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL'},
    {'entry_offset_bps':10000},
])
def test_invalid_signal_or_order_contract_rejected(changes):
    with pytest.raises(ValueError):
        Class(config(**changes))


@pytest.mark.parametrize('field',['positions','orders','inflight','_opening_pending'])
def test_second_opening_blocked(field):
    h=harness(**{field:True if field=='_opening_pending' else [object()]})
    h._enter(-1,100,2)
    assert not h.submitted


def test_sizing_current_equity_and_measurement_is_not_cap(monkeypatch,capsys):
    h=harness(config=config(initial_capital=100000,max_total_exposure_fraction=0.001))
    monkeypatch.setattr(m,'account_exposure_snapshot',lambda *a,**kw: SimpleNamespace(current_equity=1000,current_gross_exposure=0,reserved_open_order_exposure=0))
    h._enter(-1,100,2)
    assert len(h.submitted)==1
    order=h.submitted[0]
    assert order['post_only'] and not order.get('reduce_only',False)
    assert order['quantity']*float(order['price']) <= 1000*h.config.order_fraction
    event=json.loads(capsys.readouterr().out.removeprefix('EDGE_EVENT ').strip())
    assert event['event']=='order_sizing.approved'
    assert event['context']['maximum_notional']==1000


@pytest.mark.parametrize('gross,reserved',[(900,0),(0,900)])
def test_account_exposure_refusal_is_typed(monkeypatch,capsys,gross,reserved):
    h=harness()
    monkeypatch.setattr(m,'account_exposure_snapshot',lambda *a,**kw: SimpleNamespace(current_equity=1000,current_gross_exposure=gross,reserved_open_order_exposure=reserved))
    h._enter(-1,100,2)
    assert not h.submitted
    event=json.loads(capsys.readouterr().out.removeprefix('EDGE_EVENT ').strip())
    assert event['error']['code']=='order_sizing_exposure_limit_exceeded'
    assert event['error']['effect']=='known_no_effect'
    assert event['error']['retry_safe'] is False
    assert event['error']['recovery']=='correct_input'


def test_cancel_target_before_close_and_no_duplicate_close():
    h=harness(positions=[object()],orders=[object()])
    h._close()
    assert h.canceled and not h.closed
    h.orders=[]
    h._close()
    assert h.closed==[{'reduce_only':True}]
    h.inflight=[object()]
    h._close()
    assert len(h.closed)==1


def test_cancel_rejection_latches_and_retries_cancel():
    h=harness(positions=[object()],orders=[object()])
    h._close()
    Class.on_order_cancel_rejected(h,None)
    h._close()
    assert h._faulted and len(h.canceled)==2 and not h.closed


def test_partial_opening_retains_ownership_until_terminal():
    h=harness(_opening_pending=True,orders=[object()])
    Class.on_order_filled(h,None)
    assert h._opening_pending
    h.orders=[]
    Class.on_order_filled(h,None)
    assert not h._opening_pending


@pytest.mark.parametrize('side',[1,-1])
def test_loss_stop_and_hold_limit(side):
    args=dict(close=100-side*11,entry=100,entry_atr=2,side=side,stop_atr=5,min_stop_bps=20,hold=1,limit=40)
    assert m.exit_required(**args)
    assert not m.exit_required(**dict(args,close=100))
    assert m.exit_required(**dict(args,close=100,hold=40))
    assert m.exit_required(**dict(args,close=100,entry_atr=0))


def test_signal_causality():
    if hasattr(m,'excursion_fade_direction'):
        assert m.excursion_fade_direction(None,1,0.5)==0
        assert m.excursion_fade_direction(0,1,0.5)==-1
        assert m.excursion_fade_direction(1,1,0.5)==0
        assert m.excursion_fade_direction(0,-1,0.5)==1
    else:
        s=m.DonchianState(2,2)
        s.advance(101,99,100)
        s.advance(101,99,100)
        assert s.advance(104,100,103)[0]==0
        assert s.advance(103,99,100)[0]==-1


def bar_harness():
    h=harness()
    h.signal_bar_type=h.config.bar_type
    h._last_bar_ns=None
    h._advance=lambda bar: (0,0,2) if hasattr(m,'KeltnerState') else (0,2)
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    h.bar=SimpleNamespace(bar_type=h.signal_bar_type,ts_event=180000000000,close=scalar(100))
    return h


def test_actual_position_target_is_reduce_only():
    h=bar_harness()
    h.positions=[SimpleNamespace(avg_px_open=100,quantity=3.25)]
    Class.on_bar(h,h.bar)
    assert len(h.submitted)==1
    assert h.submitted[0]['reduce_only'] and h.submitted[0]['post_only']
    assert h.submitted[0]['quantity']==3.25


def test_partial_entry_remainder_canceled_at_ttl():
    h=bar_harness()
    h._opening_pending=True
    h.orders=[object()]
    h.positions=[SimpleNamespace(avg_px_open=100,quantity=1)]
    Class.on_bar(h,h.bar)
    assert h.canceled and not h.submitted


def test_unknown_restart_atr_exits_before_warmup():
    h=bar_harness()
    h.positions=[SimpleNamespace(avg_px_open=100,quantity=1)]
    h._entry_atr=0
    h._advance=lambda bar:None
    Class.on_bar(h,h.bar)
    assert h._faulted and h.closed==[{'reduce_only':True}]


def test_nonmonotonic_stream_faults_and_closes():
    h=bar_harness()
    h.positions=[SimpleNamespace(avg_px_open=100,quantity=1)]
    h._last_bar_ns=h.bar.ts_event
    Class.on_bar(h,h.bar)
    assert h._faulted and h.closed==[{'reduce_only':True}]


def test_rejected_close_stays_latched():
    h=harness(positions=[object()],_exit_pending=True)
    Class.on_order_rejected(h,None)
    assert h._exit_pending
    h._close()
    assert h.closed==[{'reduce_only':True}]


def test_all_opening_sizing_calls_supply_exposure():
    import ast
    tree=ast.parse((ROOT/'strategy.py').read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='capital_fraction_decision']
    assert calls
    for call in calls:
        assert {'current_equity','current_gross_exposure','reserved_open_order_exposure'} <= {k.arg for k in call.keywords}


def test_manifest_parameters_and_compatibility_match_default():
    preset=json.loads((ROOT/'configs/default.json').read_text())
    manifest=json.loads((ROOT/'marketplace.json').read_text())
    compatibility=json.loads((ROOT/'exchange_compatibility.json').read_text())
    params={p['name']:p for p in manifest['parameter_definitions']}
    assert set(preset['strategy'])==set(params)
    assert params['max_equivalent_leverage']['role']=='public_runtime'
    assert params['max_total_exposure_fraction']['editable'] is False
    assert params['max_total_exposure_fraction']['role']=='strategy_private'
    assert compatibility['strategy']==ROOT.name
    assert compatibility['instrument_scope']['reference_instrument_ids']==[preset['strategy']['instrument_id']]
    assert preset['backtest']['markets'][0]['bar_type']==preset['strategy']['bar_type']
    assert preset['strategy'].get('is_backtest',True) is True
