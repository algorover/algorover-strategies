"""敞口达到上限只拒绝当次开仓，不能阻断以后的正常循环。"""

from types import SimpleNamespace

from algorover_backtest_core.order_sizing import OrderSizingError, OrderSizingErrorCode
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.models import FixedFeeModel
from nautilus_trader.model.currencies import USDC
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money, Price, Quantity

from ..model import Rules
from ..strategy import NettingDcaTest, NettingDcaTestConfig, NettingTestExecution
from .test_stateful_resume import _native_instrument


def test_exposure_cap_skips_order_then_reopens_after_position_closed():
    class TracedDca(NettingDcaTest):
        def __init__(self, config):
            super().__init__(config)
            self.rejections = []

        def sizing_failure(self, error):
            self.rejections.append(error.code)
            super().sizing_failure(error)

    instrument = _native_instrument()
    engine = BacktestEngine()
    try:
        engine.add_venue(venue=Venue('DYDX'), oms_type=OmsType.NETTING, account_type=AccountType.MARGIN,
                         base_currency=USDC, starting_balances=[Money(10000, USDC)],
                         fee_model=FixedFeeModel(Money('0.05', USDC)))
        engine.add_instrument(instrument)
        config = NettingDcaTestConfig(instrument_id=instrument.id,
            bar_type=BarType.from_str('BTC-USD-PERP.DYDX-1-MINUTE-LAST-EXTERNAL'), oms_type='NETTING',
            initial_capital=10000, leverage=1, order_fraction=0.5, max_equivalent_leverage=0.51)
        strategy = TracedDca(config)
        engine.add_strategy(strategy)
        data = []
        for minute, price in [(1, '100.00'), (2, '100.00'), (3, '101.00'), (4, '101.00')]:
            ts = minute * 60_000_000_000
            px = Price.from_str(price)
            data.append(QuoteTick(instrument.id, px, px, Quantity.from_str('1000.000'),
                                  Quantity.from_str('1000.000'), ts, ts))
            data.append(Bar(config.bar_type, px, px, px, px, Quantity.from_str('1000.000'), ts + 1, ts + 1))
        engine.add_data(data)
        engine.run(streaming=True)
        strategy.settle_terminals()
        orders = sorted(engine.cache.orders(), key=lambda item: item.ts_init)
        # 第二根 bar 仍有仓位，敞口不足以再开仓；第三根止盈后第四根允许新开仓。
        assert strategy.rejections == [OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED]
        assert [order.side for order in orders] == [OrderSide.BUY, OrderSide.SELL, OrderSide.BUY]
        assert [order.ts_init for order in orders] == [60_000_000_001, 180_000_000_001, 240_000_000_001]
        assert orders[1].is_reduce_only and not strategy.model.entries_blocked
        assert not strategy.execution_uncertain
    finally:
        engine.dispose()


def test_other_sizing_failure_still_blocks_entries():
    strategy = SimpleNamespace(slug='netting-dca-test', instrument_id='BTC-USD-PERP.DYDX',
                               model=SimpleNamespace(entries_blocked=False))
    NettingTestExecution.sizing_failure(strategy, OrderSizingError(OrderSizingErrorCode.INVALID_QUANTITY, 'invalid'))
    assert strategy.model.entries_blocked
    # 后续敞口拒绝不能清除其他错误造成的阻断。
    NettingTestExecution.sizing_failure(strategy, OrderSizingError(OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED, 'limit'))
    assert strategy.model.entries_blocked


def test_exposure_limit_retry_is_limited_to_dydx():
    for venue, blocked in [('DYDX', False), ('BINANCE', True), ('BYBIT', True)]:
        strategy = SimpleNamespace(slug='netting-dca-test', instrument_id=f'BTC-PERP.{venue}',
                                   model=SimpleNamespace(entries_blocked=False))
        NettingTestExecution.sizing_failure(strategy, OrderSizingError(OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED, 'limit'))
        assert strategy.model.entries_blocked is blocked, venue


def test_actual_rounded_order_cannot_exceed_cap_when_equity_has_fallen(monkeypatch):
    from decimal import Decimal
    from unittest.mock import Mock
    from .. import strategy as module

    # 所有案例共用 sizing 的真实公式，使用固定快照隔离不同敞口边界。
    for gross, reserved, multiplier, allowed in [
        ('4200', '0', '1', False),       # 目标额 500 可过，但实际 1000 会超限。
        ('3000', '0', '2', True),        # 非 1 合约乘数，恰好达到上限。
        ('3000.01', '0', '2', False),
        ('3900', '100', '1', True),      # 含在途保留额时精确等于上限。
        ('3900', '100.01', '1', False),
    ]:
        snapshot = SimpleNamespace(current_equity=5000.0, current_gross_exposure=float(gross),
                                   reserved_open_order_exposure=float(reserved))
        monkeypatch.setattr(module, 'account_exposure_snapshot', lambda *args, **kwargs: snapshot)
        rules = Rules(Decimal(multiplier), Decimal('0.001'), Decimal('0.001'), Decimal('0'))
        model = SimpleNamespace(rules=rules, frame=SimpleNamespace(ask=Decimal('100'), bid=Decimal('100')),
                                entries_blocked=False, terminal=Mock())
        config = SimpleNamespace(initial_capital=10000, leverage=10, order_fraction=0.01,
                                 max_total_exposure_fraction=1, max_equivalent_leverage=1)
        order = SimpleNamespace(client_order_id='test-local-order')
        owner = SimpleNamespace(model=model, config=config, portfolio=None, cache=None,
            instrument=SimpleNamespace(size_precision=3), instrument_id='BTC-USD-PERP.DYDX', slug='netting-dca-test',
            native_ids={}, model_ids={}, order_factory=SimpleNamespace(market=Mock(return_value=order)),
            submit_order=Mock(), execution_uncertain=False)
        owner.opening_decision = lambda plan, price: NettingTestExecution.opening_decision(owner, plan, price)
        owner.sizing_failure = lambda error: NettingTestExecution.sizing_failure(owner, error)
        plan = SimpleNamespace(key=1, buy=True, quantity=Decimal('10.000'), reduce_only=False,
                               target_notional=Decimal('500'))
        NettingTestExecution.submit_plan(owner, plan)
        assert owner.submit_order.call_count == int(allowed), (gross, reserved, multiplier)
        assert model.terminal.call_count == int(not allowed)
        assert not model.entries_blocked and not owner.execution_uncertain


def test_actual_notional_recheck_only_applies_to_dydx(monkeypatch):
    from decimal import Decimal
    from unittest.mock import Mock
    from .. import strategy as module

    snapshot = SimpleNamespace(current_equity=5000.0, current_gross_exposure=4200.0,
                               reserved_open_order_exposure=0.0)
    monkeypatch.setattr(module, 'account_exposure_snapshot', lambda *args, **kwargs: snapshot)
    for venue, accepted in [('DYDX', False), ('BINANCE', True), ('BYBIT', True)]:
        rules = Rules(Decimal('1'), Decimal('0.001'), Decimal('0.001'), Decimal('0'))
        model = SimpleNamespace(rules=rules, frame=SimpleNamespace(ask=Decimal('100'), bid=Decimal('100')),
                                entries_blocked=False, terminal=Mock())
        config = SimpleNamespace(initial_capital=10000, leverage=10, order_fraction=0.01,
                                 max_total_exposure_fraction=1, max_equivalent_leverage=1)
        order = SimpleNamespace(client_order_id='local-order')
        owner = SimpleNamespace(model=model, config=config, portfolio=None, cache=None,
            instrument=SimpleNamespace(size_precision=3), instrument_id=f'BTC-PERP.{venue}', slug='netting-dca-test',
            native_ids={}, model_ids={}, order_factory=SimpleNamespace(market=Mock(return_value=order)),
            submit_order=Mock(), execution_uncertain=False)
        owner.opening_decision = lambda plan, price: NettingTestExecution.opening_decision(owner, plan, price)
        owner.sizing_failure = lambda error: NettingTestExecution.sizing_failure(owner, error)
        plan = SimpleNamespace(key=1, buy=True, quantity=Decimal('10.000'), reduce_only=False,
                               target_notional=Decimal('500'))
        NettingTestExecution.submit_plan(owner, plan)
        assert owner.submit_order.call_count == int(accepted), venue
        assert model.terminal.call_count == int(not accepted), venue
