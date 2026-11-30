"""Native execution boundary for quick NETTING and V3 risk-contract tests."""
from decimal import Decimal

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision,
    validate_order_minimums, order_quantity_invalid_error,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection, emit_runtime_event, encode_runtime_event,
)
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.trading.strategy import Strategy

from .resume import capture_state, load_state, restore_model

from .model import ZERO, Frame, Rules, Settings, TestModel, number


class NettingTestExecution(Strategy):
    slug = ''
    mode = ''

    def __init__(self, config):
        super().__init__(config)
        self.instrument_id = config.instrument_id
        self.instrument = None
        self.model = None
        self.last_bar_ts = None
        self.native_ids = {}
        self.model_ids = {}
        self.awaiting_terminal = {}
        self.cancel_requested = set()
        self.started = False
        self.execution_uncertain = False
        self.last_warning = {}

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
        timestamp_mode = getattr(c, 'bar_timestamp_mode', 'AUTO')
        if timestamp_mode not in ('AUTO', 'NATIVE', 'OPEN', 'CLOSE'):
            raise ValueError('INVALID_BAR_TIMESTAMP_MODE')
        if timestamp_mode == 'AUTO' and str(self.instrument_id).rsplit('.', 1)[-1] == 'OKX':
            raise ValueError('BAR_TIMESTAMP_MODE_REQUIRED')

    def on_save(self):
        return capture_state(self)

    def on_load(self, state):
        load_state(self, state)

    def on_start(self):
        c = self.config
        if c.oms_type != 'NETTING':
            raise ValueError('NETTING_REQUIRED')
        self.validate_market_config()
        if c.initial_capital < c.minimum_account_balance:
            raise ValueError('INITIAL_CAPITAL_BELOW_MINIMUM_ACCOUNT_BALANCE')
        self.instrument = self.cache.instrument(self.instrument_id)
        i = self.instrument
        if (i is None or i.is_inverse or str(i.quote_currency) != 'USDT'
                or str(i.get_settlement_currency()) != 'USDT'):
            raise ValueError('LINEAR_USDT_INSTRUMENT_REQUIRED')
        is_keep_resume = getattr(self, 'algorover_context', {}).get('resumed') is True
        if self.cache.orders_open() or (self.cache.positions_open() and not is_keep_resume):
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
        self.subscribe_bars(c.bar_type)
        self.started = True

    def settle_terminals(self):
        for key, reason in list(self.awaiting_terminal.items()):
            order = self.cache.order(self.native_ids[key])
            if order is None or not order.is_closed:
                continue
            if number(order.filled_qty) != self.model.orders[key].filled:
                continue  # Cancel ack is not proof that all fill callbacks arrived.
            self.model.terminal(key, reason)
            del self.awaiting_terminal[key]

    def completed_bar_close_ns(self, bar):
        """返回规范化收盘纳秒时间；输入口径不明确时返回 None，禁止决策。"""
        ts_event = int(bar.ts_event)
        timestamp_mode = getattr(self.config, 'bar_timestamp_mode', 'AUTO')
        venue = str(self.instrument_id).rsplit('.', 1)[-1]
        if timestamp_mode == 'NATIVE':
            # 预设明确声明使用现有原生适配器契约，不依据 ts_init 猜测。
            # 同一预设可换市场；规范化 catalog 则显式选择 OPEN 或 CLOSE。
            timestamp_mode = 'OPEN' if venue == 'OKX' else 'CLOSE'
        if timestamp_mode == 'AUTO':
            # OKX 原生数据和不同 catalog 可使用不同语义；ts_init 相等或较晚
            # 都不能证明 ts_event 是开盘还是收盘，因此必须由输入配置明确声明。
            if venue == 'OKX':
                return None
            timestamp_mode = 'CLOSE'
        if timestamp_mode == 'OPEN':
            return ts_event + self.config.decision_interval_seconds * 1_000_000_000
        if timestamp_mode == 'CLOSE':
            return ts_event
        return None

    def on_bar(self, bar):
        # EXTERNAL bars are delivered at completion. Never reconstruct intrabar
        # decisions from OHLC or drive orders with a timer and cached prices.
        if not self.started or bar.bar_type != self.config.bar_type:
            return
        now_ns = self.clock.timestamp_ns()
        now = int(now_ns // 1_000_000_000)
        self.settle_terminals()
        if self.execution_uncertain:
            return
        self.cancel_timed_out(now)
        close_ns = self.completed_bar_close_ns(bar)
        if close_ns is None:
            self.warn_once('BAR_TIMESTAMP_MODE_REQUIRED', now)
            return
        # 去重、时效和模型使用同一个物理收盘时刻，避免两种表示重复决策，
        # 也避免 catalog 收盘时间与实时开盘时间衔接时误删下一根有效 K 线。
        if self.last_bar_ts is not None and close_ns <= self.last_bar_ts:
            return
        age_ns = now_ns - close_ns
        if not 0 <= age_ns <= self.config.max_bar_age_seconds * 1_000_000_000:
            self.warn_once('FRESH_COMPLETED_BAR_REQUIRED', now)
            return
        price = number(bar.close)
        if price <= 0:
            self.warn_once('VALID_BAR_PRICE_REQUIRED', now)
            return
        self.last_bar_ts = close_ns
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
        # 持仓始于真实成交时间；用实际收盘时刻比较到期，不能再减去开盘时间。
        # 回调延迟不推进模型时间；保留纳秒对应的精确小数秒，避免取整让
        # 毫秒收盘与不足一秒的成交错误跨过持仓期限，不使用浮点时间。
        frame = Frame(Decimal(close_ns) / 1_000_000_000, price, price,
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
        if self.model is not None:
            # Shared sizing failures require corrected input, not automatic retries.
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
        if str(event.commission.currency) != 'USDT':
            self.execution_uncertain = True
            self.event('strategy.paused', reason='FEE_CONVERSION_REQUIRED')
            return
        self.model.fill(key, str(event.trade_id), number(event.last_qty), number(event.last_px),
                        number(event.commission.as_decimal()),
                        Decimal(int(event.ts_event)) / 1_000_000_000)
        plan = self.model.orders[key]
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
        self.execution_uncertain = True
        self.event('strategy.paused', reason='CANCEL_STATUS_REQUIRES_RECONCILIATION')

    def on_event(self, event):
        if type(event).__name__ != 'PositionAdjusted' or event.instrument_id != self.instrument_id:
            return
        if (event.quantity_change not in (None, ZERO) or event.pnl_change is None
                or str(event.pnl_change.currency) != 'USDT'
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


class NettingGridTestConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    decision_interval_seconds: int = 60
    max_bar_age_seconds: int = 60
    # AUTO 保留非 OKX 交易所原有收盘口径；OKX 必须显式选择 OPEN 或 CLOSE。
    bar_timestamp_mode: str = 'AUTO'
    order_timeout_seconds: int = 120
    minimum_account_balance: float = 100.0
    take_profit_fraction: float = 0.0015
    stop_loss_fraction: float = 0.01
    max_drawdown_fraction: float = 0.2
    max_hold_seconds: int = 3600
    initial_direction: str = "LONG"
    grid_spacing: float = 0.0015


class NettingGridTest(NettingTestExecution):
    slug = "netting-grid-test"
    mode = "grid"
