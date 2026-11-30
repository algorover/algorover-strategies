"""策略账本离线恢复；未知持仓或在途单始终拒绝启动。"""
import json
import hashlib
from types import MappingProxyType, SimpleNamespace
from decimal import Decimal

import pytest

from ..model import D, Frame, Rules, Settings, TestModel as DcaModel
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.models import FixedFeeModel
from nautilus_trader.model.currencies import BTC, USD, USDC
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import PositionId, Symbol, TradeId, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.model.position import Position
from nautilus_trader.test_kit.stubs.events import TestEventStubs
from nautilus_trader.test_kit.stubs.execution import TestExecStubs

from ..strategy import NettingDcaTest, NettingDcaTestConfig, NettingTestExecution


def owner():
    model = DcaModel(Settings('dca', D('1000')), Rules(D('1'), D('0.001')))
    return SimpleNamespace(instrument_id='BTC-USD-PERP.DYDX', model=model, _saved_state=None,
                           _MODEL_STATE=NettingTestExecution._MODEL_STATE, last_bar_ts=42,
                           execution_uncertain=False, native_ids={}, model_ids={}, awaiting_terminal={},
                           cancel_requested=set(), last_warning={'stale': 4})


def restored(saved):
    target = owner()
    NettingTestExecution.on_load(target, saved)
    NettingTestExecution._restore_model(target)
    return target


def test_roundtrip_flat_ledger_preserves_timing_and_order_fill_ids():
    source = owner()
    opening = source.model.advance(Frame(60, D('100'), D('100'), D('10000')))
    source.model.fill(opening.key, 'trade-open', opening.quantity, D('100'), D('0.5'), 60)
    source.model.terminal(opening.key)
    closing = source.model.advance(Frame(120, D('98'), D('98'), D('10000')))
    source.model.fill(closing.key, 'trade-close', closing.quantity, D('98'), D('0.49'), 120)
    source.model.terminal(closing.key)
    source.model.apply_funding('funding-1', D('1.25'))
    target = restored(NettingTestExecution.on_save(source))
    assert target.model.position == 0
    assert target.model.realized == source.model.realized
    assert target.model.fees == source.model.fees
    assert target.model.funding_events == {'funding-1'}
    assert target.model.orders[opening.key].fills == {'trade-open'}
    assert target.model.sequence == source.model.sequence
    assert target.model.next_decision == source.model.next_decision
    assert target.last_bar_ts == 42 and target.last_warning == {'stale': 4}
    # 已恢复的节奏不会在原决策时间之前额外发出新单。
    assert target.model.advance(Frame(121, D('100'), D('100'), D('10000'))) is None


def test_inflight_order_and_open_position_are_saved_but_recovery_fails_closed():
    source = owner()
    opening = source.model.advance(Frame(60, D('100'), D('100'), D('10000')))
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        restored(NettingTestExecution.on_save(source))
    source.model.fill(opening.key, 'trade-open', opening.quantity, D('100'), D('0.5'), 60)
    source.model.terminal(opening.key)
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        restored(NettingTestExecution.on_save(source))


def test_wrong_instrument_and_invalid_state_are_rejected():
    source = owner()
    saved = NettingTestExecution.on_save(source)
    target = owner()
    target.instrument_id = 'ETH-USD-PERP.DYDX'
    with pytest.raises(ValueError, match='INVALID_SAVED_STATE'):
        NettingTestExecution.on_load(target, saved)
    value = json.loads(saved['netting_dca_test_v1'])
    value['model']['position'] = {'decimal': 'NaN'}
    invalid = {'netting_dca_test_v1': json.dumps(value).encode()}
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        restored(invalid)


def test_non_dydx_incomplete_owner_cannot_create_keep_checkpoint():
    # 非 dYdX 不再保存空状态；缺少完整缓存/配置的旧快照不能冒充可恢复账本。
    source = owner()
    source.instrument_id = 'BTCUSDT-PERP.BINANCE'
    source.settle_terminals = lambda: None
    source.cache = SimpleNamespace(positions_open=lambda: [], orders_open=lambda: [object()], orders_inflight=lambda: [])
    with pytest.raises(ValueError, match='KEEP_STATE_NOT_QUIESCENT'):
        NettingTestExecution.on_save(source)


def test_actual_nautilus_save_load_roundtrip():
    config = NettingDcaTestConfig(instrument_id=InstrumentId.from_str('BTC-USD-PERP.DYDX'),
        bar_type=BarType.from_str('BTC-USD-PERP.DYDX-1-MINUTE-LAST-EXTERNAL'),
        initial_capital=10000, leverage=1, order_fraction=0.01, max_equivalent_leverage=1)
    source = NettingDcaTest(config)
    engine = BacktestEngine()
    engine.add_strategy(source)
    source.model = DcaModel(Settings('dca', D('1000')), Rules(D('1'), D('0.001')))
    source.model.next_decision = 123
    saved = source.save()
    target = NettingDcaTest(config)
    other_engine = BacktestEngine()
    other_engine.add_strategy(target)
    target.load(saved)
    target.model = DcaModel(Settings('dca', D('1000')), Rules(D('1'), D('0.001')))
    target._restore_model()
    assert target.model.next_decision == 123


def _native_instrument():
    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str('BTC-USD-PERP.DYDX'), raw_symbol=Symbol('BTC-USD'),
        base_currency=BTC, quote_currency=USD, settlement_currency=USDC, is_inverse=False,
        price_precision=2, size_precision=3, price_increment=Price.from_str('0.01'),
        size_increment=Quantity.from_str('0.001'), min_quantity=Quantity.from_str('0.001'),
        max_quantity=None, min_notional=None, max_notional=None, min_price=None, max_price=None,
        margin_init=Decimal('0.05'), margin_maint=Decimal('0.025'),
        maker_fee=Decimal('0.0002'), taker_fee=Decimal('0.0005'), ts_event=0, ts_init=0,
    )


def _native_strategy(initial_capital=10000):
    config = NettingDcaTestConfig(instrument_id=InstrumentId.from_str('BTC-USD-PERP.DYDX'),
        bar_type=BarType.from_str('BTC-USD-PERP.DYDX-1-MINUTE-LAST-EXTERNAL'), oms_type='NETTING',
        initial_capital=initial_capital, leverage=1, order_fraction=0.01, max_equivalent_leverage=1)
    engine = BacktestEngine()
    strategy = NettingDcaTest(config)
    engine.add_strategy(strategy)
    engine.cache.add_instrument(_native_instrument())
    return engine, strategy


def _position_checkpoint(*, partial=False, terminal=True):
    engine, source = _native_strategy()
    source.algorover_context = MappingProxyType({'resumed': False, 'instance_id': 'si-1', 'package_digest': 'sha256:package'})
    source.on_start()
    plan = source.model.advance(Frame(60, D('100'), D('100'), D('10000')))
    instrument = engine.cache.instrument(source.instrument_id)
    order = TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY,
                                       quantity=instrument.make_qty(plan.quantity), strategy_id=source.id)
    fill = TestEventStubs.order_filled(order, instrument, trade_id=TradeId('trade-open'),
        position_id=PositionId('P-1'), last_px=Price.from_str('100.00'), commission=Money('0.05', USDC),
        last_qty=Quantity.from_str('0.400') if partial else None)
    source.model_ids[str(order.client_order_id)] = plan.key
    source.native_ids[plan.key] = order.client_order_id
    source.on_order_filled(fill)
    if terminal:
        source.model.terminal(plan.key)
    source.awaiting_terminal.clear()
    engine.cache.add_position(Position(instrument, fill), OmsType.NETTING)
    return source.save(), fill


def _restore_native(saved, fill, *, initial_capital=10000, overrides=None):
    engine, target = _native_strategy(initial_capital)
    # 独立验证解析器与仓位证据；真实 resumed 启动由 on_start 提前拒绝。
    target.algorover_context = MappingProxyType({'resumed': False})
    target.on_start()
    # 模拟 Host 从持久化的真实成交事件重建 Nautilus Position，不连接交易所。
    event = OrderFilled.from_dict(OrderFilled.to_dict(fill))
    engine.cache.add_position(Position(engine.cache.instrument(target.instrument_id), event), OmsType.NETTING)
    target.load(saved)
    proof = {'instance_id': 'si-1', 'instrument_id': str(target.instrument_id),
             'signed_quantity': str(fill.last_qty), 'checkpoint_id': 'checkpoint-1',
             'trade_ids': (str(fill.trade_id),),
             'state_sha256': hashlib.sha256(saved['netting_dca_test_v1']).hexdigest()}
    proof.update(overrides or {})
    target.algorover_context = MappingProxyType({'resumed': True, 'instance_id': 'si-1',
        'package_digest': 'sha256:package', 'verified_positions': (MappingProxyType(proof),)})
    target._restore_model()
    return target


@pytest.mark.parametrize('partial', [False, True])
def test_nautilus_position_checkpoint_without_funding_evidence_cannot_resume(partial):
    saved, fill = _position_checkpoint(partial=partial)
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION') as error:
        _restore_native(saved, fill)
    assert str(error.value.__cause__) == 'FUNDING_EVIDENCE_UNAVAILABLE'


def test_nautilus_partial_fill_with_unresolved_order_cannot_resume():
    # 已有部分成交但剩余量终态未知时，不能据持仓快照推断订单已结束。
    saved, fill = _position_checkpoint(partial=True, terminal=False)
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        _restore_native(saved, fill)


def test_partial_fill_and_real_cancel_checkpoint_remains_blocked_until_funding_verified():
    from .test_terminal_cleanup import _partial_order

    engine, source, plan, order, fill = _partial_order()
    source.algorover_context = MappingProxyType({'resumed': False, 'instance_id': 'si-1', 'package_digest': 'sha256:package'})
    canceled = TestEventStubs.order_canceled(order)
    order.apply(canceled)
    source.on_order_canceled(canceled)
    # 保存路径必须通过缓存中的真实撤单与逐笔成交检查结清剩余订单。
    saved = source.save()
    assert order.is_closed and plan.terminal and source.model.pending is None
    assert source.model.position == D('0.5') and source.model.cost == D('100')
    assert source.model.fees == D('0.025') and plan.fills == {'partial-fill'}
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION') as error:
        _restore_native(saved, fill)
    assert str(error.value.__cause__) == 'FUNDING_EVIDENCE_UNAVAILABLE'
    engine.dispose()


def test_nautilus_restore_rejects_position_cost_mismatch():
    saved, fill = _position_checkpoint()
    changed = OrderFilled.to_dict(fill)
    changed['last_px'] = '101.00'
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION') as error:
        _restore_native(saved, OrderFilled.from_dict(changed))
    assert str(error.value.__cause__) == 'UNVERIFIED_POSITION'


def test_matching_engine_fill_checkpoint_stays_blocked_without_funding_evidence():
    # 真实 Nautilus 回测撮合的仓位也不能绕过尚未实现的资金费证明。
    instrument = _native_instrument()
    engine = BacktestEngine()
    engine.add_venue(venue=Venue('DYDX'), oms_type=OmsType.NETTING, account_type=AccountType.MARGIN,
                     base_currency=USDC, starting_balances=[Money(10000, USDC)],
                     fee_model=FixedFeeModel(Money('0.05', USDC)))
    engine.add_instrument(instrument)
    config = NettingDcaTestConfig(instrument_id=instrument.id,
        bar_type=BarType.from_str('BTC-USD-PERP.DYDX-1-MINUTE-LAST-EXTERNAL'), oms_type='NETTING',
        initial_capital=10000, leverage=1, order_fraction=0.01, max_equivalent_leverage=1)
    source = NettingDcaTest(config)
    source.algorover_context = MappingProxyType({'resumed': False, 'instance_id': 'si-1', 'package_digest': 'sha256:package'})
    engine.add_strategy(source)
    ts = 60_000_000_000
    quote = QuoteTick(instrument.id, Price.from_str('100.00'), Price.from_str('100.00'),
                      Quantity.from_str('100.000'), Quantity.from_str('100.000'), ts, ts)
    bar = Bar(config.bar_type, Price.from_str('100.00'), Price.from_str('100.00'),
              Price.from_str('100.00'), Price.from_str('100.00'), Quantity.from_str('100.000'), ts + 1, ts + 1)
    engine.add_data([quote, bar])
    engine.run(streaming=True)
    source.settle_terminals()
    positions = engine.cache.positions_open()
    assert len(positions) == 1 and source.model.position > 0 and source.model.pending is None
    fill = positions[0].events[0]
    saved = source.save()
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION') as error:
        _restore_native(saved, fill)
    assert str(error.value.__cause__) == 'FUNDING_EVIDENCE_UNAVAILABLE'


@pytest.mark.parametrize('overrides', [
    {'signed_quantity': '2'}, {'instance_id': 'other'}, {'trade_ids': ()},
    {'state_sha256': 'bad'}, {'checkpoint_id': ''}, {'trade_ids': ('trade-open', 'trade-open')},
])
def test_nautilus_restore_rejects_mismatched_host_proof(overrides):
    saved, fill = _position_checkpoint()
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        _restore_native(saved, fill, overrides=overrides)


def test_nautilus_restore_rejects_changed_configuration():
    saved, fill = _position_checkpoint()
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        _restore_native(saved, fill, initial_capital=11000)


def test_caller_funding_flag_cannot_bypass_missing_independent_evidence():
    saved, fill = _position_checkpoint()
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION') as error:
        _restore_native(saved, fill, overrides={'funding_complete': True, 'funding_entries': ()})
    assert str(error.value.__cause__) == 'FUNDING_EVIDENCE_UNAVAILABLE'


def test_nonzero_checkpoint_funding_cannot_be_verified_by_aggregate():
    saved, fill = _position_checkpoint()
    value = json.loads(saved['netting_dca_test_v1'])
    value['model']['funding_events'] = {'set': ['f1', 'f2']}
    value['model']['funding'] = {'decimal': '0.3'}
    value['model']['cycle_funding'] = {'decimal': '0.2'}
    saved = {'netting_dca_test_v1': json.dumps(value).encode()}
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION') as error:
        _restore_native(saved, fill)
    assert str(error.value.__cause__) == 'FUNDING_EVIDENCE_UNAVAILABLE'


def test_nautilus_restore_rejects_position_without_host_context():
    saved, fill = _position_checkpoint()
    engine, target = _native_strategy()
    engine.cache.add_position(Position(engine.cache.instrument(target.instrument_id), fill), OmsType.NETTING)
    target.load(saved)
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        target.on_start()


def test_nautilus_restore_rejects_other_strategy_position():
    saved, fill = _position_checkpoint()
    data = OrderFilled.to_dict(fill)
    data['strategy_id'] = 'OTHER-001'
    other = OrderFilled.from_dict(data)
    with pytest.raises(ValueError, match='REQUIRES_RECONCILIATION'):
        _restore_native(saved, other)


def test_flat_snapshot_does_not_claim_external_position():
    saved, fill = _position_checkpoint()
    value = json.loads(saved['netting_dca_test_v1'])
    value['model']['position'] = {'decimal': '0'}
    flat = {'netting_dca_test_v1': json.dumps(value).encode()}
    engine, target = _native_strategy()
    engine.cache.add_position(Position(engine.cache.instrument(target.instrument_id), fill), OmsType.NETTING)
    target.load(flat)
    with pytest.raises(ValueError, match='INDEPENDENT_FLAT_ACCOUNT_REQUIRED'):
        target.on_start()
