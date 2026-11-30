"""净仓保仓状态协议；仅序列化有限类型，不使用 pickle。"""
from decimal import Decimal
from dataclasses import fields
import hashlib
import json
from types import MappingProxyType
from nautilus_trader.model.identifiers import ClientOrderId
from .model import Frame, OrderPlan, number, ZERO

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
        result = number(value['decimal'])
        if not result.is_finite():
            raise ValueError('NON_FINITE_STATE')
        return result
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


MODEL_FIELDS = ('position', 'cost', 'realized', 'fees', 'funding', 'cycle_realized', 'cycle_fees',
                'cycle_funding', 'cumulative_open_notional', 'opened_at', 'anchor', 'peak_equity',
                'layers_filled', 'orders', 'sequence', 'next_decision', 'exit_reason', 'halted',
                'entries_blocked', 'cancel_open_requested', 'frame', 'funding_events')
KEY = 'netting_keep_v1'


def validate_position(owner):
    """模型必须与独占的真实缓存仓位一致，不能仅删除空仓门禁。"""
    positions = owner.cache.positions_open()
    if (owner.cache.orders_open() or owner.cache.orders_inflight() or len(positions) > 1
            or any(p.instrument_id != owner.instrument_id or p.strategy_id != owner.id for p in positions)):
        raise ValueError('KEEP_STATE_NOT_QUIESCENT')
    quantity = sum((number(p.quantity) * (1 if p.is_long else -1) for p in positions), ZERO)
    if quantity != owner.model.position:
        raise ValueError('KEEP_POSITION_MISMATCH')
    # Native 平均成本为浮点，模型为 Decimal；仅允许小于一个价格精度单位的舍入差。
    tolerance = Decimal(1).scaleb(-owner.instrument.price_precision)
    if positions and abs(number(positions[0].avg_px_open) - owner.model.cost) >= tolerance:
        raise ValueError('KEEP_COST_MISMATCH')


def capture_state(owner):
    """返回 {netting_keep_v1: bytes}；只接受已归账终态的静默账本。"""
    if owner.model is None:
        raise ValueError('KEEP_MODEL_MISSING')
    owner.settle_terminals()
    if owner.model.pending is not None or owner.awaiting_terminal or owner.execution_uncertain:
        raise ValueError('KEEP_STATE_REQUIRES_RECONCILIATION')
    validate_position(owner)
    context = getattr(owner, 'algorover_context', {})
    value = {'version': 1, 'instrument_id': str(owner.instrument_id),
             'instance_id': context.get('instance_id'), 'package_digest': context.get('package_digest'),
             'config': _configuration_contract(owner), 'model_contract': _model_contract(owner.model),
             'model': {name: _state_value(getattr(owner.model, name)) for name in MODEL_FIELDS},
             'last_bar_ts': owner.last_bar_ts, 'native_ids': {str(k): str(v) for k, v in owner.native_ids.items()},
             'model_ids': owner.model_ids, 'cancel_requested': sorted(owner.cancel_requested),
             'last_warning': owner.last_warning}
    return {KEY: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()}


def load_state(owner, state):
    """只解析并暂存，持仓核对推迟到 Host 设置只读上下文后的 on_start。"""
    try:
        raw = state[KEY]
        value = json.loads(raw)
        if (value['version'] != 1 or value['instrument_id'] != str(owner.instrument_id)
                or set(value['model']) != set(MODEL_FIELDS)):
            raise ValueError('INVALID_KEEP_STATE')
        owner._keep_state = value
        owner._keep_sha = hashlib.sha256(raw).hexdigest()
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        raise ValueError('INVALID_KEEP_STATE') from error


def restore_model(owner):
    """恢复保持原账本和决策水位，禁止把旧包/配置或无证明的状态当作新运行。"""
    context = getattr(owner, 'algorover_context', None)
    saved = getattr(owner, '_keep_state', None)
    if (not isinstance(context, MappingProxyType) or context.get('resumed') is not True or not saved
            or not isinstance(context.get('netting_checkpoint_sha256'), str)
            or context['netting_checkpoint_sha256'] != getattr(owner, '_keep_sha', None)
            or not saved['instance_id'] or saved['instance_id'] != context.get('instance_id')
            or not saved['package_digest'] or saved['package_digest'] != context.get('package_digest')):
        raise ValueError('KEEP_CHECKPOINT_REQUIRED')
    if saved['config'] != _configuration_contract(owner) or saved['model_contract'] != _model_contract(owner.model):
        raise ValueError('KEEP_CONFIGURATION_CHANGED')
    try:
        values = {name: _restore_value(value) for name, value in saved['model'].items()}
        # 只允许终态订单，不在恢复中猜测在途单和成交数量。
        orders = values['orders']
        if (not isinstance(orders, dict) or any(type(k) is not int or not isinstance(v, OrderPlan)
                                              or k != v.key or not v.terminal for k, v in orders.items())):
            raise ValueError('INVALID_KEEP_ORDERS')
        for name, value in values.items():
            original = getattr(owner.model, name)
            if isinstance(original, Decimal) and (not isinstance(value, Decimal) or not value.is_finite()):
                raise ValueError('INVALID_KEEP_NUMBER')
            if name == 'next_decision':
                # 网格以 Decimal 保存亚秒时间，不能按模型初值 int(0) 拒绝合法恢复。
                if type(value) is not int and not (isinstance(value, Decimal) and value.is_finite()):
                    raise ValueError('INVALID_KEEP_TIME')
            elif type(original) in (bool, int) and type(value) is not type(original):
                raise ValueError('INVALID_KEEP_FLAG')
        if values['layers_filled'] < 0 or values['sequence'] < 0:
            raise ValueError('INVALID_KEEP_COUNTER')
        if any(type(plan.buy) is not bool or type(plan.reduce_only) is not bool
               or type(plan.terminal) is not bool or not isinstance(plan.quantity, Decimal)
               or not isinstance(plan.filled, Decimal) or plan.quantity <= ZERO
               or not ZERO <= plan.filled <= plan.quantity for plan in orders.values()):
            raise ValueError('INVALID_KEEP_ORDERS')
        for name, value in values.items():
            setattr(owner.model, name, value)
        owner.model.pending = None
        owner.last_bar_ts = saved['last_bar_ts']
        owner.native_ids = {int(k): ClientOrderId(v) for k, v in saved['native_ids'].items()}
        owner.model_ids = saved['model_ids']
        owner.cancel_requested = set(saved['cancel_requested'])
        owner.last_warning = saved['last_warning']
        validate_position(owner)
        owner._keep_state = None
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as error:
        raise ValueError('INVALID_KEEP_STATE') from error
