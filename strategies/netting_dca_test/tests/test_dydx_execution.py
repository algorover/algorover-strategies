"""验证 dYdX 结算币边界与成交生命周期，不连接账户或发送订单。"""
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from types import MappingProxyType

import pytest

from ..model import D, Frame, Rules, Settings, TestModel as DcaModel
from ..strategy import NettingTestExecution


def instrument(quote, settlement, *, inverse=False):
    return NS(is_inverse=inverse, quote_currency=quote, get_settlement_currency=lambda: settlement,
              multiplier='1', size_increment='0.001', min_quantity=None, min_notional=None,
              taker_fee='0.0005')


def startup(venue, quote, settlement, *, inverse=False, positions=None, saved_state=None, context=None):
    ident = f'BTC-USD-PERP.{venue}'
    config = NS(instrument_id=ident, bar_type=f'{ident}-1-MINUTE-LAST-EXTERNAL',
                oms_type='NETTING', initial_capital=10000, minimum_account_balance=100,
                leverage=1, order_fraction=.01, decision_interval_seconds=60,
                max_bar_age_seconds=60, order_timeout_seconds=120,
                take_profit_fraction=.003, stop_loss_fraction=.01,
                max_drawdown_fraction=.2, max_hold_seconds=3600)
    inst = instrument(quote, settlement, inverse=inverse)
    cache = NS(instrument=lambda _: inst, positions_open=lambda: positions or [], orders_open=lambda: [])
    owner = NS(config=config, instrument_id=ident, cache=cache, mode='dca', event=lambda *a, **k: None,
               validate_market_config=lambda: None, subscribe_bars=lambda _: None, started=False,
               _saved_state=saved_state)
    if context is not None:
        owner.algorover_context = context
    NettingTestExecution.on_start(owner)
    return owner


@pytest.mark.parametrize(('venue', 'quote', 'settlement'), [
    ('DYDX', 'USD', 'USDC'), ('BINANCE', 'USDT', 'USDT'), ('OKX', 'USDT', 'USDT'),
])
def test_start_accepts_only_supported_venue_currency_pair(venue, quote, settlement):
    owner = startup(venue, quote, settlement)
    assert owner.started
    assert owner.settlement_currency == settlement


@pytest.mark.parametrize(('venue', 'quote', 'settlement', 'inverse'), [
    ('DYDX', 'USDT', 'USDT', False), ('DYDX', 'USD', 'USD', False),
    ('DYDX', 'USD', 'USDC', True), ('BINANCE', 'USD', 'USDC', False),
    ('OKX', 'USDC', 'USDC', False),
])
def test_start_rejects_other_currency_pairs_and_inverse_contracts(venue, quote, settlement, inverse):
    with pytest.raises(ValueError, match='INSTRUMENT_REQUIRED'):
        startup(venue, quote, settlement, inverse=inverse)


@pytest.mark.parametrize('venue', ['BINANCE', 'BYBIT'])
def test_non_dydx_saved_state_cannot_bypass_existing_flat_account_requirement(venue):
    # 即使注入保存状态，其他交易所仍按旧规则拒绝带仓启动。
    with pytest.raises(ValueError, match='INDEPENDENT_FLAT_ACCOUNT_REQUIRED'):
        startup(venue, 'USDT', 'USDT', positions=[object()], saved_state={'version': 1})


def test_dydx_resume_without_verified_host_checkpoint_is_rejected():
    # Host auto 只恢复简单属性，不能将缺失的 TestModel 视为可信检查点。
    context = MappingProxyType({'resumed': True, 'segment_id': 'segment'})
    with pytest.raises(ValueError, match='DYDX_RESUME_REQUIRES_VERIFIED_CHECKPOINT'):
        startup('DYDX', 'USD', 'USDC', context=context)
    # 注入不完整保存数据也不能绕过缺失 Host 检查点证明。
    with pytest.raises(ValueError, match='DYDX_RESUME_REQUIRES_VERIFIED_CHECKPOINT'):
        startup('DYDX', 'USD', 'USDC', context=context, saved_state={'version': 1})


@pytest.mark.parametrize(('venue', 'quote', 'settlement', 'resumed'), [
    ('DYDX', 'USD', 'USDC', False), ('BINANCE', 'USDT', 'USDT', False), ('OKX', 'USDT', 'USDT', False),
])
def test_first_dydx_and_other_venues_keep_existing_startup(venue, quote, settlement, resumed):
    assert startup(venue, quote, settlement, context=MappingProxyType({'resumed': resumed})).started


def test_dydx_invalid_host_context_fails_closed():
    with pytest.raises(ValueError, match='DYDX_RESUME_CONTEXT_UNVERIFIED'):
        startup('DYDX', 'USD', 'USDC', context={'resumed': True})


def execution(settlement='USDC'):
    events, canceled = [], []
    model = DcaModel(Settings('dca', D('1000')), Rules(D('1'), D('.001')),
                     lambda event, **values: events.append((event, values)))
    owner = NS(model=model, model_ids={}, awaiting_terminal={}, execution_uncertain=False,
               settlement_currency=settlement, event=lambda event, **kw: events.append((event, kw)),
               cancel_pending=lambda: canceled.append(True), instrument_id='BTC-USD-PERP.DYDX')
    return owner, events, canceled


def fill(owner, plan, qty, price, fee, trade, currency='USDC'):
    owner.model_ids[str(plan.key)] = plan.key
    event = NS(client_order_id=str(plan.key), trade_id=trade, last_qty=D(qty), last_px=D(price),
               commission=NS(currency=currency, as_decimal=lambda: Decimal(fee)), ts_event=1_000_000_000)
    NettingTestExecution.on_order_filled(owner, event)


def test_dydx_partial_open_and_full_exit_book_usdc_fees():
    owner, _, canceled = execution()
    model = owner.model
    opening = model.advance(Frame(0, D('100'), D('100'), D('10000')))
    fill(owner, opening, '4', '100', '.2', 'open-1')
    assert model.position == D('4') and model.fees == D('.2') and canceled == [True]
    model.terminal(opening.key, 'canceled')
    close = model.advance(Frame(60, D('98'), D('98'), D('10000')))
    assert close.reduce_only and close.quantity == D('4')
    fill(owner, close, '4', '98', '.196', 'close-1')
    assert model.position == 0 and model.fees == D('.396')
    assert owner.awaiting_terminal[close.key] == 'filled'
    assert not owner.execution_uncertain


def test_dydx_full_open_and_partial_exit_keep_actual_position():
    owner, _, canceled = execution()
    model = owner.model
    opening = model.advance(Frame(0, D('100'), D('100'), D('10000')))
    fill(owner, opening, '10', '100', '.5', 'open')
    model.terminal(opening.key)
    close = model.advance(Frame(60, D('98'), D('98'), D('10000')))
    fill(owner, close, '3', '98', '.147', 'close-part')
    assert model.position == D('7') and model.fees == D('.647')
    assert canceled == [True] and not owner.execution_uncertain
    model.terminal(close.key, 'canceled')
    remaining = model.advance(Frame(120, D('100'), D('100'), D('10000')))
    assert remaining.reduce_only and remaining.quantity == D('7')


def test_usdt_venue_still_books_usdt_commission():
    owner, _, _ = execution('USDT')
    plan = owner.model.advance(Frame(0, D('100'), D('100'), D('10000')))
    fill(owner, plan, '10', '100', '.5', 'usdt-open', 'USDT')
    assert owner.model.position == D('10') and owner.model.fees == D('.5')
    assert not owner.execution_uncertain


@pytest.mark.parametrize(('settlement', 'fee_currency'), [('USDC', 'USDT'), ('USDT', 'USDC')])
def test_mismatched_fee_pauses_without_booking_fill(settlement, fee_currency):
    owner, events, _ = execution(settlement)
    plan = owner.model.advance(Frame(0, D('100'), D('100'), D('10000')))
    fill(owner, plan, '1', '100', '.1', 'wrong-fee', fee_currency)
    assert owner.execution_uncertain and owner.model.position == 0
    assert events[-1][1]['reason'] == 'FEE_CONVERSION_REQUIRED'


def test_funding_requires_settlement_currency():
    owner, events, _ = execution()
    def event(currency):
        return type('PositionAdjusted', (), dict(instrument_id=owner.instrument_id, quantity_change=None,
            pnl_change=NS(currency=currency, as_decimal=lambda: D('2')), adjustment_type='FUNDING', id='f1'))()
    NettingTestExecution.on_event(owner, event('USDC'))
    assert owner.model.cycle_funding == D('2')
    NettingTestExecution.on_event(owner, event('USDT'))
    assert owner.execution_uncertain and owner.model.cycle_funding == D('2')
    assert events[-1][1]['reason'] == 'POSITION_ADJUSTMENT_REQUIRES_RECONCILIATION'


def test_default_dydx_variant_has_consistent_market_and_settlement():
    root = Path(__file__).resolve().parents[1]
    preset = json.loads((root / 'configs/default.json').read_text())
    variant = preset['backtest']['venue_variants']['DYDX']
    market = variant['markets'][0]
    assert variant['strategy']['instrument_id'] == market['instrument_id'] == 'BTC-USD-PERP.DYDX'
    assert variant['strategy']['bar_type'] == market['bar_type']
    assert market['venue'] == 'DYDX' and variant['venues']['DYDX']['base_currency'] == 'USDC'
