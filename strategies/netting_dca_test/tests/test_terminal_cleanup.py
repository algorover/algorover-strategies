"""撤单标记只能在真实订单终态和策略成交账本一致后清理。"""

import json

import pytest
from nautilus_trader.model.currencies import USDC
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import PositionId, TradeId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.test_kit.stubs.events import TestEventStubs
from nautilus_trader.test_kit.stubs.execution import TestExecStubs

from ..model import D, Frame
from ..strategy import NettingTestExecution
from .test_stateful_resume import _native_strategy


def _partial_order():
    engine, strategy = _native_strategy()
    strategy.on_start()
    plan = strategy.model.advance(Frame(60, D('100'), D('100'), D('10000')))
    instrument = engine.cache.instrument(strategy.instrument_id)
    order = TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY,
                                      quantity=instrument.make_qty(plan.quantity), strategy_id=strategy.id)
    engine.cache.add_order(order)
    order.apply(TestEventStubs.order_submitted(order))
    order.apply(TestEventStubs.order_accepted(order))
    fill = TestEventStubs.order_filled(
        order, instrument, trade_id=TradeId('partial-fill'), position_id=PositionId('P-1'), last_qty=Quantity.from_str('0.500'),
        last_px=Price.from_str('100.00'), commission=Money('0.025', USDC),
    )
    order.apply(fill)
    strategy.model_ids[str(order.client_order_id)] = plan.key
    strategy.native_ids[plan.key] = order.client_order_id
    # 这里模拟已经发出撤单；不触发实际执行客户端。
    strategy.model.fill(plan.key, str(fill.trade_id), D('0.5'), D('100'), D('0.025'), 60)
    strategy.cancel_requested.add(plan.key)
    return engine, strategy, plan, order, fill


def test_partial_fill_cancel_is_settled_before_checkpoint_and_terminal_replay_is_idempotent():
    _, strategy, plan, order, fill = _partial_order()
    canceled = TestEventStubs.order_canceled(order)
    order.apply(canceled)
    strategy.on_order_canceled(canceled)
    assert plan.key in strategy.cancel_requested
    saved = json.loads(strategy.on_save()['netting_dca_test_v1'])
    assert saved['cancel_requested'] == [] and saved['awaiting_terminal'] == {}
    assert saved['pending_key'] is None and strategy.model.position == D('0.5')
    assert plan.terminal and strategy.model.layers_filled == 1
    strategy.on_order_canceled(canceled)
    strategy.settle_terminals()
    assert strategy.cancel_requested == set() and strategy.awaiting_terminal == {}
    assert strategy.model.position == D('0.5') and strategy.model.layers_filled == 1
    strategy.on_order_filled(fill)
    assert not strategy.execution_uncertain and strategy.model.position == D('0.5')


def test_conflicting_fill_replay_after_terminal_requires_reconciliation():
    _, strategy, plan, order, fill = _partial_order()
    canceled = TestEventStubs.order_canceled(order)
    order.apply(canceled)
    strategy.on_order_canceled(canceled)
    strategy.settle_terminals()
    changed = OrderFilled.to_dict(fill)
    changed['last_px'] = '101.00'
    strategy.on_order_filled(OrderFilled.from_dict(changed))
    assert strategy.execution_uncertain and strategy.model.position == D('0.5')


@pytest.mark.parametrize('venue', ['BINANCE', 'BYBIT'])
def test_non_dydx_keeps_legacy_terminal_and_duplicate_fill_behavior(venue):
    engine, strategy, plan, order, fill = _partial_order()
    strategy.instrument_id = InstrumentId.from_str(f'BTC-USD-PERP.{venue}')
    canceled = TestEventStubs.order_canceled(order)
    order.apply(canceled)
    strategy.on_order_canceled(canceled)
    # 即使不满足 dYdX 的身份与交易 ID 附加检查，仍按旧版累计成交结清。
    strategy.model_ids[str(order.client_order_id)] = plan.key + 1
    strategy.settle_terminals()
    assert plan.terminal and not strategy.awaiting_terminal
    assert plan.key in strategy.cancel_requested
    strategy.model_ids[str(order.client_order_id)] = plan.key
    strategy.on_order_filled(fill)
    assert strategy.execution_uncertain and strategy.model.position == D('0.5')
    engine.dispose()


@pytest.mark.parametrize('venue', ['BINANCE', 'BYBIT'])
def test_non_dydx_cancel_rejection_always_requires_reconciliation(venue):
    engine, strategy, plan, order, _ = _partial_order()
    strategy.instrument_id = InstrumentId.from_str(f'BTC-USD-PERP.{venue}')
    canceled = TestEventStubs.order_canceled(order)
    order.apply(canceled)
    strategy.on_order_canceled(canceled)
    strategy.on_order_cancel_rejected(_cancel_rejected(order))
    assert strategy.execution_uncertain and not plan.terminal
    assert plan.key in strategy.awaiting_terminal and plan.key in strategy.cancel_requested
    engine.dispose()


@pytest.mark.parametrize('problem', ['open', 'missing_order', 'filled_mismatch', 'wrong_trade', 'wrong_identity', 'uncertain'])
def test_unverified_terminal_or_fill_keeps_cancel_and_pending(problem):
    _, strategy, plan, order, _ = _partial_order()
    if problem != 'open':
        canceled = TestEventStubs.order_canceled(order)
        order.apply(canceled)
        strategy.on_order_canceled(canceled)
    else:
        strategy.awaiting_terminal[plan.key] = 'canceled'
    if problem == 'missing_order':
        strategy.native_ids[plan.key] = type(order.client_order_id)('not-in-cache')
    elif problem == 'filled_mismatch':
        plan.filled = D('0.4')
    elif problem == 'wrong_trade':
        plan.fills = {'different-trade'}
    elif problem == 'wrong_identity':
        strategy.model_ids[str(order.client_order_id)] = plan.key + 1
    elif problem == 'uncertain':
        strategy.execution_uncertain = True
    saved = json.loads(strategy.on_save()['netting_dca_test_v1'])
    assert saved['cancel_requested'] == [plan.key]
    assert saved['pending_key'] == plan.key and not plan.terminal
    assert saved['awaiting_terminal'] == {str(plan.key): 'canceled'}


def _cancel_rejected(order, **overrides):
    from nautilus_trader.core.uuid import UUID4
    from nautilus_trader.model.events import OrderCancelRejected
    fields = dict(trader_id=order.trader_id, strategy_id=order.strategy_id,
                  instrument_id=order.instrument_id, client_order_id=order.client_order_id,
                  venue_order_id=order.venue_order_id, account_id=order.account_id,
                  reason='cancel already completed', event_id=UUID4(), ts_event=0, ts_init=0)
    fields.update(overrides)
    return OrderCancelRejected(**fields)


def test_partial_fill_then_full_fill_before_cancel_rejection_continues():
    engine, strategy, plan, order, _ = _partial_order()
    instrument = engine.cache.instrument(strategy.instrument_id)
    final = TestEventStubs.order_filled(order, instrument, trade_id=TradeId('final-fill'),
        last_qty=Quantity.from_str('0.500'), last_px=Price.from_str('100.00'), commission=Money('0.025', USDC))
    order.apply(final)
    strategy.on_order_filled(final)
    assert order.is_closed and strategy.awaiting_terminal[plan.key] == 'filled'
    rejection = _cancel_rejected(order)
    strategy.on_order_cancel_rejected(rejection)
    assert not strategy.execution_uncertain and plan.terminal and strategy.model.pending is None
    assert not strategy.cancel_requested and not strategy.awaiting_terminal
    assert strategy.model.position == D('1') and strategy.model.fees == D('0.05')
    # 重复回放不能重复记账或重新冻结。
    strategy.on_order_cancel_rejected(rejection)
    assert not strategy.execution_uncertain and strategy.model.position == D('1')
    engine.dispose()


def test_partial_fill_then_confirmed_cancel_before_rejection_continues():
    engine, strategy, plan, order, _ = _partial_order()
    canceled = TestEventStubs.order_canceled(order)
    order.apply(canceled)
    strategy.on_order_canceled(canceled)
    strategy.on_order_cancel_rejected(_cancel_rejected(order))
    assert not strategy.execution_uncertain and plan.terminal and strategy.model.pending is None
    assert strategy.model.position == D('0.5') and not strategy.cancel_requested
    engine.dispose()


@pytest.mark.parametrize('problem', ['open', 'fill_missing', 'fill_id_mismatch', 'other_account', 'already_uncertain'])
def test_cancel_rejection_without_complete_proof_stays_paused(problem):
    from nautilus_trader.model.identifiers import AccountId
    engine, strategy, plan, order, _ = _partial_order()
    if problem != 'open':
        canceled = TestEventStubs.order_canceled(order)
        order.apply(canceled)
        strategy.on_order_canceled(canceled)
    if problem == 'fill_missing':
        plan.filled = D('0.4')
    elif problem == 'fill_id_mismatch':
        plan.fills = {'not-the-fill'}
    elif problem == 'already_uncertain':
        strategy.execution_uncertain = True
    event = _cancel_rejected(order, **({'account_id': AccountId('OTHER-001')} if problem == 'other_account' else {}))
    strategy.on_order_cancel_rejected(event)
    assert strategy.execution_uncertain and not plan.terminal and plan.key in strategy.cancel_requested
    engine.dispose()


def test_backtest_matching_engine_partial_fill_cancel_race_does_not_stop_later_decisions():
    from nautilus_trader.backtest.engine import BacktestEngine
    from nautilus_trader.backtest.models import FixedFeeModel, TwoTierFillModel
    from nautilus_trader.model.data import Bar, BarType, QuoteTick
    from nautilus_trader.model.enums import AccountType, OmsType
    from nautilus_trader.model.identifiers import Venue
    from ..strategy import NettingDcaTest, NettingDcaTestConfig
    from .test_stateful_resume import _native_instrument

    class TracedDca(NettingDcaTest):
        def __init__(self, config):
            super().__init__(config)
            self.cancel_rejections = []

        def on_order_cancel_rejected(self, event):
            super().on_order_cancel_rejected(event)
            self.cancel_rejections.append(self.execution_uncertain)

    instrument = _native_instrument()
    engine = BacktestEngine()
    engine.add_venue(venue=Venue('DYDX'), oms_type=OmsType.NETTING, account_type=AccountType.MARGIN,
        base_currency=USDC, starting_balances=[Money(200000, USDC)],
        fee_model=FixedFeeModel(Money('0.05', USDC)), fill_model=TwoTierFillModel())
    engine.add_instrument(instrument)
    config = NettingDcaTestConfig(instrument_id=instrument.id,
        bar_type=BarType.from_str('BTC-USD-PERP.DYDX-1-MINUTE-LAST-EXTERNAL'), oms_type='NETTING',
        initial_capital=200000, leverage=1, order_fraction=0.01, max_equivalent_leverage=1)
    strategy = TracedDca(config)
    engine.add_strategy(strategy)
    data = []
    for minute, price in [(1, '100.00'), (2, '101.00'), (3, '101.00')]:
        ts = minute * 60_000_000_000
        px = Price.from_str(price)
        data.append(QuoteTick(instrument.id, px, px, Quantity.from_str('1000.000'),
                              Quantity.from_str('1000.000'), ts, ts))
        data.append(Bar(config.bar_type, px, px, px, px, Quantity.from_str('1000.000'), ts + 1, ts + 1))
    engine.add_data(data)
    engine.run(streaming=True)
    strategy.settle_terminals()
    orders = engine.cache.orders()
    assert len(orders) >= 2
    assert len([event for event in orders[0].events if isinstance(event, OrderFilled)]) >= 2
    assert strategy.cancel_rejections and not any(strategy.cancel_rejections)
    assert not strategy.execution_uncertain
    engine.dispose()
