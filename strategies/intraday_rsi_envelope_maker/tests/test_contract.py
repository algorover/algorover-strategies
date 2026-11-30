"""Offline runtime contracts; no historical profitability claims."""
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy, instantiate_config_class
from nautilus_trader.model.objects import Price, Quantity
from strategies.intraday_rsi_envelope_maker import strategy as m

PACKAGE = Path(__file__).resolve().parents[1]
C = m.IntradayRsiEnvelopeMaker


def stub():
    c = NS(**json.loads((PACKAGE/'configs/default.json').read_text())['strategy'])
    s = NS(config=c, id='test', instrument=NS(multiplier=1., min_quantity=Quantity.from_str('0.001'),
        min_notional=None, make_price=lambda x: Price.from_str(f'{x:.2f}'),
        make_qty=lambda x, **kw: Quantity.from_str(f'{int(x*1000)/1000:.3f}')),
        cache=NS(orders_open=Mock(return_value=[]), orders_inflight=Mock(return_value=[]), positions_open=Mock(return_value=[])),
        portfolio=NS(is_net_long=lambda _: True), _faulted=False, _opening_pending=False,
        _exit_pending=False, _cancel_retry=False, _entry_atr=1., _entry_wait=0, _hold=0,
        submit_order=Mock(), cancel_all_orders=Mock(), close_all_positions=Mock(),
        order_factory=NS(limit=Mock(return_value=object())))
    for name in ['_positions','_pending','_working_orders','_close']:
        setattr(s,name,MethodType(getattr(C,name),s))
    return s


@pytest.mark.parametrize('preset',['default','hype'])
def test_real_discovery_and_config(preset):
    d=resolve_strategy(PACKAGE.name,strategies_root=PACKAGE.parent)
    raw=json.loads((PACKAGE/f'configs/{preset}.json').read_text())['strategy']
    c=instantiate_config_class(d.config_cls,raw)
    assert isinstance(d.strategy_cls(c),C)
    assert raw.get('is_backtest',True) is True


@pytest.mark.parametrize('previous,current,expected',[(None,1,0),(0,0.8,-1),(0,-0.8,1),(0.8,0.9,0),(-0.8,-0.9,0)])
def test_fresh_signal_crossing(previous,current,expected):
    assert m.excursion_fade_direction(previous,current,.7)==expected


@pytest.mark.parametrize('gross,reserved,equity',[(0,0,1000),(0,0,500),(200,0,1000),(0,200,1000)])
def test_current_equity_and_exposure(gross,reserved,equity,capsys):
    s=stub()
    with patch.object(m,'account_exposure_snapshot',return_value=NS(current_equity=equity,current_gross_exposure=gross,reserved_open_order_exposure=reserved)):
        C._enter(s,1,100.,1.)
    e=json.loads(capsys.readouterr().out.split('EDGE_EVENT ')[1])
    if gross or reserved:
        s.submit_order.assert_not_called()
        assert e['error']==dict(code='order_sizing_exposure_limit_exceeded',effect='known_no_effect',retry_safe=False,recovery='correct_input',source_code='ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')
    else:
        assert e['context']['target_notional']==equity*.9
        assert e['context']['maximum_notional']==equity
        assert s.order_factory.limit.call_args.kwargs['post_only'] is True
        s.submit_order.assert_called_once()


@pytest.mark.parametrize('kind',['position','open','inflight','pending'])
def test_second_opening_is_blocked(kind):
    s=stub()
    if kind=='position': s.cache.positions_open.return_value=[object()]
    elif kind=='open': s.cache.orders_open.return_value=[object()]
    elif kind=='inflight': s.cache.orders_inflight.return_value=[object()]
    else: s._opening_pending=True
    C._enter(s,1,100.,1.)
    s.submit_order.assert_not_called()


@pytest.mark.parametrize('event',['on_order_denied','on_order_expired'])
def test_execution_failure_latches_actual_position_exit(event):
    s=stub();s.cache.positions_open.return_value=[object()]
    getattr(C,event)(s,None)
    assert s._faulted and s._exit_pending
    s._close()
    s.close_all_positions.assert_called_once_with(s.config.instrument_id,reduce_only=True)


def test_close_waits_for_cancellation_then_reduces_actual_position():
    s=stub();s.cache.positions_open.return_value=[object()];s.cache.orders_open.return_value=[object()]
    s._close();s.close_all_positions.assert_not_called();s.cancel_all_orders.assert_called_once()
    s.cache.orders_open.return_value=[];s._close()
    s.close_all_positions.assert_called_once_with(s.config.instrument_id,reduce_only=True)


@pytest.mark.parametrize('side,close,hold,expected',[(1,94,1,True),(-1,106,1,True),(1,101,80,True),(1,99,1,False)])
def test_loss_and_time_exit(side,close,hold,expected):
    assert m.exit_required(close=close,entry=100,entry_atr=1,side=side,stop_atr=5,min_stop_bps=20,hold=hold,limit=80)==expected


def test_no_implicit_exposure_inputs():
    tree=ast.parse((PACKAGE/'strategy.py').read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='capital_fraction_decision']
    assert calls
    for call in calls:
        assert {'current_equity','current_gross_exposure','reserved_open_order_exposure','max_equivalent_leverage'} <= {k.arg for k in call.keywords}


def bar_stub(s,close):
    s.signal_bar_type=s.config.bar_type
    return NS(bar_type=s.signal_bar_type,close=Price.from_str(f'{close:.2f}'))


def test_restart_exits_before_indicator_warmup():
    s=stub();s._entry_atr=0
    s.cache.positions_open.return_value=[NS(avg_px_open=100)]
    s._advance=Mock(return_value=None)
    C.on_bar(s,bar_stub(s,100))
    assert s._faulted
    s.close_all_positions.assert_called_once_with(s.config.instrument_id,reduce_only=True)


@pytest.mark.parametrize('close,hold',[(94,0),(100,79)])
def test_on_bar_loss_and_timeout_reduce_position(close,hold):
    s=stub();s._hold=hold
    s.cache.positions_open.return_value=[NS(avg_px_open=100,quantity=Quantity.from_str('1'))]
    s._advance=Mock(return_value=(0,0,1))
    C.on_bar(s,bar_stub(s,close))
    s.close_all_positions.assert_called_once_with(s.config.instrument_id,reduce_only=True)
    s.submit_order.assert_not_called()


def test_take_profit_uses_actual_position_quantity():
    s=stub();qty=Quantity.from_str('0.123')
    s.cache.positions_open.return_value=[NS(avg_px_open=100,quantity=qty)]
    s._advance=Mock(return_value=(0,0,1))
    C.on_bar(s,bar_stub(s,100))
    args=s.order_factory.limit.call_args.kwargs
    assert args['quantity']==qty and args['reduce_only'] and args['post_only']
    assert float(args['price'])==103.


@pytest.mark.parametrize('event',['on_order_denied','on_order_expired','on_order_rejected'])
def test_failure_cancels_remaining_target_before_closing(event):
    s=stub();s.cache.positions_open.return_value=[object()];s.cache.orders_open.return_value=[object()]
    getattr(C,event)(s,None);s._close()
    s.cancel_all_orders.assert_called_once()
    s.close_all_positions.assert_not_called()
    s.cache.orders_open.return_value=[];s._close()
    s.close_all_positions.assert_called_once_with(s.config.instrument_id,reduce_only=True)
