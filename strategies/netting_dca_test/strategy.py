"""Native execution boundary for quick NETTING and V3 risk-contract tests."""
from decimal import Decimal
from dataclasses import fields
import hashlib
import json
from types import MappingProxyType

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.objects import Quantity

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision,
    validate_order_minimums, order_quantity_invalid_error,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection, emit_runtime_event, encode_runtime_event,
)
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.trading.strategy import Strategy

from .resume import capture_state, load_state, restore_model

from .model import ZERO, Frame, OrderPlan, Rules, Settings, TestModel, number

def _state_value(value):
    """只序列化策略账本的有限类型，不接受可执行的对象编码。"""
    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError('NON_FINITE_STATE')
        return {'decimal': str(value)}
    if isinstance(value, set):
        return {'set': sorted(value)}
    if isinstance(value, Frame):
        return {'frame': {name: _state_value(getattr(value, name)) for name in ('now', 'bid', 'ask', 'equity')}}
    if isinstance(value, OrderPlan):
        return {'order': {name: _state_value(getattr(value, name)) for name in (
            'key', 'buy', 'quantity', 'reduce_only', 'reason', 'target_notional', 'filled', 'fills', 'terminal')}}
    if isinstance(value, dict):
        return {'dict': [[_state_value(key), _state_value(item)] for key, item in value.items()]}
    raise ValueError('UNSUPPORTED_STATE_VALUE')


def _restore_value(value):
    if value is None or type(value) in (bool, int, str):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError('INVALID_SAVED_STATE')
    if 'decimal' in value:
        return number(value['decimal'])
    if 'set' in value:
        items = value['set']
        if not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items) or len(set(items)) != len(items):
            raise ValueError('INVALID_SAVED_STATE')
        return set(items)
    if 'frame' in value:
        return Frame(**{name: _restore_value(item) for name, item in value['frame'].items()})
    if 'order' in value:
        return OrderPlan(**{name: _restore_value(item) for name, item in value['order'].items()})
    if 'dict' in value:
        pairs = [(_restore_value(key), _restore_value(item)) for key, item in value['dict']]
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('INVALID_SAVED_STATE')
        return result
    raise ValueError('INVALID_SAVED_STATE')


def _model_contract(model):
    """保存计算规则本身，避免重启时用新参数解释旧账本。"""
    return {name: {field.name: _state_value(getattr(value, field.name)) for field in fields(value)}
            for name, value in (('settings', model.settings), ('rules', model.rules))}


def _configuration_contract(strategy):
    config = getattr(strategy, 'config', None)
    instrument = getattr(strategy, 'instrument', None)
    if config is None or instrument is None:
        return None
    # Nautilus 的 config.json 包括策略参数及 order_id_tag；Host 需恢复原初始资金。
    return {'config_sha256': hashlib.sha256(config.json()).hexdigest(),
            'price_precision': instrument.price_precision, 'size_precision': instrument.size_precision}


class NettingTestExecution(Strategy):
    slug = ''
    mode = ''
    _MODEL_STATE = ('position', 'cost', 'realized', 'fees', 'funding', 'cycle_realized', 'cycle_fees',
                    'cycle_funding', 'cumulative_open_notional', 'opened_at', 'anchor', 'peak_equity',
                    'layers_filled', 'orders', 'sequence', 'next_decision', 'exit_reason', 'halted',
                    'entries_blocked', 'cancel_open_requested', 'frame', 'funding_events')

    def __init__(self, config):
        super().__init__(config)
        self.instrument_id = config.instrument_id
        self.instrument = None
        self.settlement_currency = None
        self.model = None
        self.last_bar_ts = None
        self.native_ids = {}
        self.model_ids = {}
        self.awaiting_terminal = {}
        self.cancel_requested = set()
        self.started = False
        self.execution_uncertain = False
        self.last_warning = {}
        self._saved_state = None
        self._saved_state_sha256 = None

    def on_save(self):
        if str(self.instrument_id).rsplit('.', 1)[-1] != 'DYDX':
            return capture_state(self)
        if self.model is None:
            return {}
        if self.awaiting_terminal:
            # checkpoint 可能早于下一根 K 线；仅在缓存与策略账本一致时结清终态。
            NettingTestExecution.settle_terminals(self)
        # pending 保存为订单 key，恢复时必须重连同一对象，不能创建第二份在途单。
        state = {'version': 1, 'instrument_id': str(self.instrument_id),
                 'model_contract': _model_contract(self.model), 'configuration_contract': _configuration_contract(self),
                 'package_digest': getattr(self, 'algorover_context', {}).get('package_digest'),
                 'model': {name: _state_value(getattr(self.model, name)) for name in self._MODEL_STATE},
                 'pending_key': self.model.pending.key if self.model.pending is not None else None,
                 'last_bar_ts': self.last_bar_ts, 'execution_uncertain': self.execution_uncertain,
                 'native_ids': {str(key): str(value) for key, value in self.native_ids.items()},
                 'model_ids': self.model_ids, 'awaiting_terminal': {str(key): value for key, value in self.awaiting_terminal.items()},
                 'cancel_requested': sorted(self.cancel_requested), 'last_warning': self.last_warning}
        return {'netting_dca_test_v1': json.dumps(state, sort_keys=True, separators=(',', ':')).encode('utf-8')}

    def on_load(self, state):
        if str(self.instrument_id).rsplit('.', 1)[-1] != 'DYDX':
            load_state(self, state)
            return
        try:
            if set(state) != {'netting_dca_test_v1'}:
                raise ValueError('INVALID_SAVED_STATE')
            snapshot = json.loads(state['netting_dca_test_v1'].decode('utf-8'))
            if (not isinstance(snapshot, dict) or snapshot.get('version') != 1
                    or snapshot.get('instrument_id') != str(self.instrument_id)
                    or set(snapshot.get('model', {})) != set(self._MODEL_STATE)):
                raise ValueError('INVALID_SAVED_STATE')
            self._saved_state = snapshot
            self._saved_state_sha256 = hashlib.sha256(state['netting_dca_test_v1']).hexdigest()
        except (AttributeError, KeyError, TypeError, ValueError, UnicodeError) as error:
            raise ValueError('INVALID_SAVED_STATE') from error

    def _restore_model(self):
        state = getattr(self, '_saved_state', None)
        if state is None:
            return
        try:
            decoded = {name: _restore_value(value) for name, value in state['model'].items()}
            if (state.get('model_contract') != _model_contract(self.model)
                    or state.get('configuration_contract') != _configuration_contract(self)):
                raise ValueError('SAVED_CONFIGURATION_CHANGED')
            orders = decoded['orders']
            pending_key = state['pending_key']
            if (not isinstance(orders, dict) or any(type(key) is not int or not isinstance(order, OrderPlan)
                                                    or key != order.key for key, order in orders.items())
                    or (pending_key is not None and (type(pending_key) is not int or pending_key not in orders))
                    or type(state['execution_uncertain']) is not bool):
                raise ValueError('INVALID_SAVED_STATE')
            for name, value in decoded.items():
                setattr(self.model, name, value)
            self.model.pending = orders[pending_key] if pending_key is not None else None
            self.last_bar_ts = state['last_bar_ts']
            self.execution_uncertain = state['execution_uncertain']
            self.native_ids = {int(key): ClientOrderId(value) for key, value in state['native_ids'].items()}
            self.model_ids = state['model_ids']
            self.awaiting_terminal = {int(key): value for key, value in state['awaiting_terminal'].items()}
            self.cancel_requested = set(state['cancel_requested'])
            self.last_warning = state['last_warning']
            # 在途订单与未归账成交不能从普通状态快照推测。
            if (self.model.pending is not None or self.awaiting_terminal or self.execution_uncertain):
                raise ValueError('SAVED_STATE_REQUIRES_RECONCILIATION')
            if self.model.position != ZERO:
                NettingTestExecution._verify_restored_position(self)
            self._saved_state = None
        except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as error:
            raise ValueError('SAVED_STATE_REQUIRES_RECONCILIATION') from error

    def _verify_restored_position(self):
        """仅接受 Host 原子 checkpoint 对当前缓存及完整成交水位的证明。"""
        context = getattr(self, 'algorover_context', None)
        if not isinstance(context, MappingProxyType) or context.get('resumed') is not True:
            raise ValueError('UNVERIFIED_POSITION')
        proofs = context.get('verified_positions')
        if not isinstance(proofs, tuple) or len(proofs) != 1 or not isinstance(proofs[0], MappingProxyType):
            raise ValueError('UNVERIFIED_POSITION')
        proof = proofs[0]
        positions = self.cache.positions_open()
        if (str(self.instrument_id).rsplit('.', 1)[-1] != 'DYDX' or len(positions) != 1
                or self.cache.orders_open() or self.cache.orders_inflight()
                or self._saved_state.get('configuration_contract') is None
                or not isinstance(context.get('package_digest'), str) or not context['package_digest']
                or self._saved_state.get('package_digest') != context['package_digest']
                or not isinstance(context.get('instance_id'), str) or not context['instance_id']
                or proof.get('instance_id') != context['instance_id']
                or proof.get('instrument_id') != str(self.instrument_id)
                or not isinstance(proof.get('checkpoint_id'), str) or not proof['checkpoint_id']
                or proof.get('state_sha256') != self._saved_state_sha256):
            raise ValueError('UNVERIFIED_POSITION')
        position = positions[0]
        trade_ids = proof.get('trade_ids')
        all_fills = [trade for order in self.model.orders.values() for trade in order.fills]
        position_trades = [str(event.trade_id) for event in position.events]
        if (not isinstance(trade_ids, tuple) or any(not isinstance(t, str) or not t for t in trade_ids)
                or len(set(trade_ids)) != len(trade_ids) or len(set(all_fills)) != len(all_fills)
                or set(trade_ids) != set(all_fills) or not set(position_trades) <= set(trade_ids)
                or not position_trades or position.instrument_id != self.instrument_id
                or position.strategy_id != self.id
                or number(proof['signed_quantity']) != self.model.position
                or self.actual_position() != self.model.position
                or abs(number(position.avg_px_open) - self.model.cost) > max(Decimal('1e-12'), abs(self.model.cost) * Decimal('1e-12'))):
            raise ValueError('UNVERIFIED_POSITION')
        # checkpoint 没有逐笔资金费金额/周期，Host 也尚无完整来源和事件 ID 映射；
        # 即便账户数量和成本一致，也不能由空列表或调用方布尔值推断资金费为零。
        raise ValueError('FUNDING_EVIDENCE_UNAVAILABLE')

    def event(self, event, **fields):
        # Strategy-owned domain decisions, not an invented exchange-error mapper.
        emit_runtime_event(encode_runtime_event(
            event=event, level='INFO', stage='risk_preflight', strategy_slug=self.slug,
            instrument_id=str(self.instrument_id), context=fields,
        ))

    def warn_once(self, reason, now):
        if self.last_warning.get(reason) != now // 60:
            self.last_warning[reason] = now // 60
            self.event('strategy.paused', reason=reason)

    def positions(self):
        return self.cache.positions_open(instrument_id=self.instrument_id)

    def actual_position(self):
        positions = self.positions()
        if len(positions) > 1:
            raise ValueError('NETTING_SINGLE_POSITION_REQUIRED')
        return sum((number(p.quantity) * (1 if p.is_long else -1) for p in positions), ZERO)

    def validate_market_config(self):
        c = self.config
        # Runtime 在不推送 K 线的交易所把 EXTERNAL 改成 INTERNAL 聚合，周期与价格类型不变。
        if (str(c.bar_type) not in (f'{c.instrument_id}-1-MINUTE-LAST-EXTERNAL',
                                    f'{c.instrument_id}-1-MINUTE-LAST-INTERNAL')
                or c.decision_interval_seconds != 60):
            raise ValueError('ONE_MINUTE_BAR_REQUIRED')
        if c.max_bar_age_seconds < 1 or c.order_timeout_seconds < 60:
            raise ValueError('INVALID_EXECUTION_TIMING')

    def on_start(self):
        c = self.config
        if c.oms_type != 'NETTING':
            raise ValueError('NETTING_REQUIRED')
        self.validate_market_config()
        if c.initial_capital < c.minimum_account_balance:
            raise ValueError('INITIAL_CAPITAL_BELOW_MINIMUM_ACCOUNT_BALANCE')
        self.instrument = self.cache.instrument(self.instrument_id)
        i = self.instrument
        # dYdX 线性永续以 USD 报价、USDC 结算；其他交易所仍严格要求 USDT。
        is_dydx = str(self.instrument_id).rsplit('.', 1)[-1] == 'DYDX'
        context = getattr(self, 'algorover_context', None)
        if is_dydx and context is not None:
            if not isinstance(context, MappingProxyType) or type(context.get('resumed')) is not bool:
                raise ValueError('DYDX_RESUME_CONTEXT_UNVERIFIED')
            if context['resumed']:
                # Host 尚无完整账户与资金费恢复证明，任何检查点均不能用于启动交易。
                raise ValueError('DYDX_RESUME_REQUIRES_VERIFIED_CHECKPOINT')
        required_quote, required_settlement = ('USD', 'USDC') if is_dydx else ('USDT', 'USDT')
        if (i is None or i.is_inverse or str(i.quote_currency) != required_quote
                or str(i.get_settlement_currency()) != required_settlement):
            raise ValueError('LINEAR_DYDX_USD_USDC_INSTRUMENT_REQUIRED' if is_dydx
                             else 'LINEAR_USDT_INSTRUMENT_REQUIRED')
        self.settlement_currency = required_settlement
        is_keep_resume = (not is_dydx and getattr(self, 'algorover_context', {}).get('resumed') is True)
        if (self.cache.orders_open() or (self.cache.positions_open()
                and not is_keep_resume and (not is_dydx or getattr(self, '_saved_state', None) is None))):
            raise ValueError('INDEPENDENT_FLAT_ACCOUNT_REQUIRED')
        rules = Rules(number(i.multiplier), number(i.size_increment),
                      number(i.min_quantity) if i.min_quantity is not None else ZERO,
                      number(i.min_notional.as_decimal()) if i.min_notional is not None else ZERO)
        settings = Settings(
            mode=self.mode, base_notional=number(c.initial_capital) * number(c.leverage) * number(c.order_fraction),
            interval_seconds=c.decision_interval_seconds, initial_direction=getattr(c, 'initial_direction', 'LONG'),
            grid_spacing=number(getattr(c, 'grid_spacing', 0.0015)), take_profit_fraction=number(c.take_profit_fraction),
            stop_loss_fraction=number(c.stop_loss_fraction), max_drawdown_fraction=number(c.max_drawdown_fraction),
            minimum_account_balance=number(c.minimum_account_balance), max_hold_seconds=c.max_hold_seconds,
            max_additions=getattr(c, 'max_additions', 0), taker_fee=number(i.taker_fee),
            estimated_slippage_bps=number(getattr(c, 'estimated_slippage_bps', 5)),
        )
        self.model = TestModel(settings, rules, self.event)
        if is_keep_resume:
            restore_model(self)
        if is_dydx:
            NettingTestExecution._restore_model(self)
            if self.cache.positions_open() and self.model.position == ZERO:
                raise ValueError('INDEPENDENT_FLAT_ACCOUNT_REQUIRED')
        self.subscribe_bars(c.bar_type)
        self.started = True

    def settle_terminals(self):
        for key, reason in list(self.awaiting_terminal.items()):
            if str(self.instrument_id).rsplit('.', 1)[-1] != 'DYDX':
                # 非 dYdX 保留原有终态和累计成交核对行为。
                order = self.cache.order(self.native_ids[key])
                if order is None or not order.is_closed:
                    continue
                if number(order.filled_qty) != self.model.orders[key].filled:
                    continue
                self.model.terminal(key, reason)
                del self.awaiting_terminal[key]
                continue
            # 归属、终态和成交累计任何一项不明时都保留待决与撤单标记。
            if self.execution_uncertain:
                continue
            client_id = self.native_ids.get(key)
            plan = self.model.orders.get(key)
            if (client_id is None or plan is None or self.model_ids.get(str(client_id)) != key
                    or self.model.frame is None
                    or (self.model.pending is not None and self.model.pending is not plan)
                    or (plan.terminal and self.model.pending is plan)):
                continue
            order = self.cache.order(client_id)
            if (order is None or not order.is_closed or order.client_order_id != client_id
                    or order.instrument_id != self.instrument_id or order.strategy_id != self.id
                    or getattr(order.status, 'name', None) != {
                        'filled': 'FILLED', 'canceled': 'CANCELED', 'expired': 'EXPIRED',
                        'denied': 'DENIED', 'rejected': 'REJECTED',
                    }.get(reason)):
                continue
            try:
                filled = number(order.filled_qty)
                native_fills = [event for event in order.events if type(event).__name__ == 'OrderFilled']
                trade_ids = [str(event.trade_id) for event in native_fills]
                native_total = sum((number(event.last_qty) for event in native_fills), ZERO)
                if (number(order.quantity) != plan.quantity or (order.side == OrderSide.BUY) != plan.buy
                        or not filled.is_finite() or not plan.filled.is_finite() or filled < ZERO
                        or filled != plan.filled or filled > plan.quantity or native_total != filled
                        or any(not trade_id for trade_id in trade_ids)
                        or len(set(trade_ids)) != len(trade_ids) or set(trade_ids) != plan.fills):
                    continue
            except (AttributeError, TypeError, ValueError, ArithmeticError):
                continue  # Cancel ack is not proof that all fill callbacks arrived.
            self.model.terminal(key, reason)
            del self.awaiting_terminal[key]
            self.cancel_requested.discard(key)

    def completed_bar_close_ns(self, bar):
        # OKX candle ts is the open. A bar delivered after that open has
        # ts_init later than ts_event, and its close is one minute after the open.
        # Close-stamped bars keep ts_init on ts_event. Binance and dYdX already
        # put the close time in ts_event.
        ts_event = int(bar.ts_event)
        interval_ns = self.config.decision_interval_seconds * 1_000_000_000
        if str(self.instrument_id).rsplit('.', 1)[-1] == 'OKX' and int(bar.ts_init) > ts_event:
            return ts_event + interval_ns
        return ts_event

    def on_bar(self, bar):
        # EXTERNAL bars are delivered at completion. Never reconstruct intrabar
        # decisions from OHLC or drive orders with a timer and cached prices.
        if not self.started or bar.bar_type != self.config.bar_type:
            return
        now = int(self.clock.timestamp_ns() // 1_000_000_000)
        self.settle_terminals()
        if self.execution_uncertain:
            return
        self.cancel_timed_out(now)
        if self.last_bar_ts is not None and bar.ts_event <= self.last_bar_ts:
            return
        age_ns = self.clock.timestamp_ns() - self.completed_bar_close_ns(bar)
        if not 0 <= age_ns <= self.config.max_bar_age_seconds * 1_000_000_000:
            self.warn_once('FRESH_COMPLETED_BAR_REQUIRED', now)
            return
        price = number(bar.close)
        if price <= 0:
            self.warn_once('VALID_BAR_PRICE_REQUIRED', now)
            return
        self.last_bar_ts = bar.ts_event
        if any(p.instrument_id != self.instrument_id for p in self.cache.positions_open()):
            self.execution_uncertain = True
            self.event('strategy.paused', reason='INDEPENDENT_ACCOUNT_VIOLATION')
            return
        if not self.model.reconcile(self.actual_position()):
            self.execution_uncertain = True
            return
        try:
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.instrument_id],
                                                 fallback_price=float(price))
        except OrderSizingError as error:
            self.sizing_failure(error)
            snapshot = None
        # Both model reference prices are the completed close, NOT executable
        # bid/ask quotes. Only fill callbacks establish execution prices/fees.
        # Bar time, not callback arrival time, keeps minute cadence despite lag.
        frame = Frame(int(bar.ts_event // 1_000_000_000), price, price,
                      number(snapshot.current_equity) if snapshot is not None else None)
        plan = self.model.advance(frame)
        if self.model.cancel_open_requested and self.model.pending is not None:
            self.cancel_pending()
        if plan is not None:
            self.submit_plan(plan)

    def cancel_pending(self):
        pending = self.model.pending
        if pending is None or pending.key in self.cancel_requested:
            return
        client_id = self.native_ids.get(pending.key)
        if client_id is not None:
            order = self.cache.order(client_id)
            if order is not None and not order.is_closed:
                self.cancel_requested.add(pending.key)
                self.cancel_order(order)

    def cancel_timed_out(self, now):
        pending = self.model.pending
        if pending is None:
            return
        client_id = self.native_ids.get(pending.key)
        if client_id is None:
            return
        order = self.cache.order(client_id)
        if order is not None and now - order.ts_init / 1e9 >= self.config.order_timeout_seconds:
            self.cancel_pending()
            self.warn_once('WAITING_FOR_ORDER_RECONCILIATION', now)

    def sizing_failure(self, error):
        emit_order_sizing_rejection(strategy_slug=self.slug, instrument_id=str(self.instrument_id), error=error)
        is_dydx = str(self.instrument_id).rsplit('.', 1)[-1] == 'DYDX'
        if self.model is not None and (not is_dydx or error.code != OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED):
            # dYdX 敞口上限可随仓位变化；其他交易所保留原有阻断语义。
            self.model.entries_blocked = True

    def opening_decision(self, plan, price):
        c = self.config
        snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.instrument_id],
                                             fallback_price=float(price))
        base = number(c.initial_capital) * number(c.leverage) * number(c.order_fraction)
        return capital_fraction_decision(
            initial_capital=c.initial_capital, leverage=c.leverage, order_fraction=c.order_fraction,
            max_total_exposure_fraction=c.max_total_exposure_fraction,
            max_equivalent_leverage=c.max_equivalent_leverage,
            current_equity=snapshot.current_equity,
            current_gross_exposure=snapshot.current_gross_exposure,
            reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
            price=float(price), contract_multiplier=float(self.model.rules.multiplier),
            strategy_size_multiplier=float(plan.target_notional / base),
        )

    def submit_plan(self, plan):
        rules = self.model.rules
        price = self.model.frame.ask if plan.buy else self.model.frame.bid
        try:
            decision = None if plan.reduce_only else self.opening_decision(plan, price)
            validate_order_minimums(
                quantity=float(plan.quantity), price=float(price), contract_multiplier=float(rules.multiplier),
                min_quantity=float(rules.minimum_quantity) or None,
                min_notional=float(rules.minimum_notional) or None,
            )
            # Preserve the model's Decimal quantity, already floored to the size increment.
            # Float would turn 2.34 into 2.33999... and round down one step.
            precision = int(self.instrument.size_precision)
            quantized = plan.quantity.quantize(Decimal(1).scaleb(-precision))
            if quantized != plan.quantity:
                raise order_quantity_invalid_error(raw_quantity=float(plan.quantity))
            try:
                quantity = Quantity.from_decimal(quantized)
            except (TypeError, ValueError) as error:
                raise order_quantity_invalid_error(raw_quantity=float(plan.quantity)) from error
            if number(quantity) != plan.quantity:
                raise order_quantity_invalid_error(raw_quantity=float(plan.quantity))
            minimum = validate_order_minimums(
                quantity=float(quantity), price=float(price), contract_multiplier=float(rules.multiplier),
                min_quantity=float(rules.minimum_quantity) or None,
                min_notional=float(rules.minimum_notional) or None,
            )
            if decision is not None and str(self.instrument_id).rsplit('.', 1)[-1] == 'DYDX':
                # 审批目标额基于当前权益，最终下单数量可能基于初始资金，必须再核验实际名义额。
                actual_notional = number(quantity) * price * number(rules.multiplier)
                gross = number(decision.current_gross_exposure)
                reserved = number(decision.reserved_open_order_exposure)
                maximum = number(decision.current_equity) * number(decision.max_equivalent_leverage)
                if gross + reserved + actual_notional > maximum:
                    raise OrderSizingError(OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                        'actual order would exceed the configured gross exposure limit',
                        context={'current_gross_exposure': float(gross), 'reserved_open_order_exposure': float(reserved),
                                 'target_notional': float(actual_notional), 'maximum_notional': float(maximum)})
        except OrderSizingError as error:
            self.sizing_failure(error)
            self.model.terminal(plan.key, 'sizing_rejection')
            if plan.reduce_only:
                self.execution_uncertain = True  # Unclosable dust requires Runtime/operator action.
            return
        if plan.reduce_only:
            actual = self.actual_position()
            if (plan.quantity > abs(actual) or (actual > 0) == plan.buy or actual == 0):
                self.execution_uncertain = True
                self.event('strategy.paused', reason='EXIT_POSITION_CHANGED')
                return
        else:
            emit_order_sizing_approved(strategy_slug=self.slug, instrument_id=str(self.instrument_id),
                context={'initial_capital': self.config.initial_capital, 'leverage': self.config.leverage,
                         'order_fraction': self.config.order_fraction, 'quantity': float(quantity),
                         'contract_multiplier': float(rules.multiplier),
                         'target_notional': decision.target_notional, 'actual_notional': minimum.actual_notional,
                         'current_equity': decision.current_equity,
                         'current_gross_exposure': decision.current_gross_exposure,
                         'reserved_open_order_exposure': decision.reserved_open_order_exposure,
                         'maximum_notional': decision.maximum_notional})
        order = self.order_factory.market(
            self.instrument_id, OrderSide.BUY if plan.buy else OrderSide.SELL, quantity,
            time_in_force=TimeInForce.GTC, reduce_only=plan.reduce_only,
        )
        self.native_ids[plan.key] = order.client_order_id
        self.model_ids[str(order.client_order_id)] = plan.key
        position_id = self.positions()[0].id if plan.reduce_only else None
        self.submit_order(order, position_id=position_id)

    def on_order_filled(self, event):
        key = self.model_ids.get(str(event.client_order_id))
        if key is None:
            return
        plan = self.model.orders[key]
        if (str(self.instrument_id).rsplit('.', 1)[-1] == 'DYDX'
                and plan.terminal and str(event.trade_id) in plan.fills):
            # 已终结订单的重复成交只能与缓存中的真实原事件一致时忽略。
            try:
                cached = self.cache.order(self.native_ids[key])
                matches = [item for item in cached.events if type(item).__name__ == 'OrderFilled'
                           and str(item.trade_id) == str(event.trade_id)]
                fields = ('client_order_id', 'instrument_id', 'strategy_id', 'venue_order_id', 'account_id',
                          'order_side', 'last_qty', 'last_px', 'commission', 'ts_event')
                if len(matches) == 1 and all(getattr(matches[0], name) == getattr(event, name) for name in fields):
                    return
            except (AttributeError, KeyError, TypeError):
                pass
            self.execution_uncertain = True
            self.event('strategy.paused', reason='FILL_REPLAY_REQUIRES_RECONCILIATION')
            return
        # 手续费和资金费必须与实际结算币一致，不把其他币种隐式按 1:1 换算。
        if str(event.commission.currency) != self.settlement_currency:
            self.execution_uncertain = True
            self.event('strategy.paused', reason='FEE_CONVERSION_REQUIRED')
            return
        self.model.fill(key, str(event.trade_id), number(event.last_qty), number(event.last_px),
                        number(event.commission.as_decimal()), int(event.ts_event // 1_000_000_000))
        if plan.terminal:
            self.execution_uncertain = True
        elif plan.filled == plan.quantity:
            self.awaiting_terminal[key] = 'filled'
        else:
            self.cancel_pending()  # Keep actual partial fill; no fictitious full position.

    def terminal_event(self, event, reason, failure=False):
        key = self.model_ids.get(str(event.client_order_id))
        if key is not None:
            self.awaiting_terminal[key] = reason
            if failure:
                # Runtime owns classification/recovery; never parse exchange reason text.
                self.model.entries_blocked = True
                if self.model.orders[key].reduce_only:
                    self.execution_uncertain = True

    def on_order_canceled(self, event):
        self.terminal_event(event, 'canceled')

    def on_order_expired(self, event):
        self.terminal_event(event, 'expired')

    def on_order_denied(self, event):
        self.terminal_event(event, 'denied', failure=True)

    def on_order_rejected(self, event):
        self.terminal_event(event, 'rejected', failure=True)

    def on_order_cancel_rejected(self, event):
        if str(self.instrument_id).rsplit('.', 1)[-1] != 'DYDX':
            # 非 dYdX 保持撤单失败后要求对账的原有行为。
            self.execution_uncertain = True
            self.event('strategy.paused', reason='CANCEL_STATUS_REQUIRES_RECONCILIATION')
            return
        # 撤单与最终成交可能交错；只接受同一订单的真实终态和完整成交账本。
        try:
            key = self.model_ids.get(str(event.client_order_id))
            plan = self.model.orders.get(key)
            client_id = self.native_ids.get(key)
            order = self.cache.order(client_id) if client_id is not None else None
            reason = {'FILLED': 'filled', 'CANCELED': 'canceled', 'EXPIRED': 'expired'}.get(
                getattr(getattr(order, 'status', None), 'name', None))
            if (not self.execution_uncertain and plan is not None and order is not None and reason is not None
                    and event.client_order_id == client_id and event.trader_id == order.trader_id
                    and event.strategy_id == order.strategy_id == self.id
                    and event.instrument_id == order.instrument_id == self.instrument_id
                    and event.venue_order_id == order.venue_order_id and event.account_id == order.account_id
                    and (key in self.cancel_requested or plan.terminal)
                    and self.awaiting_terminal.get(key, reason) == reason):
                self.awaiting_terminal[key] = reason
                self.settle_terminals()
                if plan.terminal and key not in self.awaiting_terminal and key not in self.cancel_requested:
                    return
        except (AttributeError, KeyError, TypeError, ValueError):
            pass  # 无法确认事件身份时仍需对账。
        self.execution_uncertain = True
        self.event('strategy.paused', reason='CANCEL_STATUS_REQUIRES_RECONCILIATION')

    def on_event(self, event):
        if type(event).__name__ != 'PositionAdjusted' or event.instrument_id != self.instrument_id:
            return
        if (event.quantity_change not in (None, ZERO) or event.pnl_change is None
                or str(event.pnl_change.currency) != self.settlement_currency
                or 'FUNDING' not in str(event.adjustment_type).upper()):
            self.execution_uncertain = True
            self.event('strategy.paused', reason='POSITION_ADJUSTMENT_REQUIRES_RECONCILIATION')
            return
        self.model.apply_funding(str(event.id), number(event.pnl_change.as_decimal()))

    def on_stop(self):
        if self.started:
            self.unsubscribe_bars(self.config.bar_type)
            self.cancel_all_orders(self.instrument_id)
            self.close_all_positions(self.instrument_id, reduce_only=True)
            self.event('strategy.stopped', reconciliation_required=True)


class NettingDcaTestConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    decision_interval_seconds: int = 60
    max_bar_age_seconds: int = 60
    order_timeout_seconds: int = 120
    minimum_account_balance: float = 100.0
    take_profit_fraction: float = 0.003
    stop_loss_fraction: float = 0.01
    max_drawdown_fraction: float = 0.2
    max_hold_seconds: int = 3600


class NettingDcaTest(NettingTestExecution):
    slug = "netting-dca-test"
    mode = "dca"
