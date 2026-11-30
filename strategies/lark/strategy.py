"""Lark: after a streak of falling (rising) closes, a maker bid (ask) just beyond the last close.

Pattern-gated scalper. After ``streak`` consecutive lower closes a post-only bid is placed
``entry_offset_pct`` percent below the last close; after ``streak`` consecutive higher closes a post-only
ask is placed the same distance above. The order is sized at ``equity x leverage x order_fraction`` and is
cancelled if still unfilled after ``entry_ttl_bars`` bars. A fill rests a reduce-only take-profit limit
order (maker) ``take_profit_pct`` percent from the entry price; a position still open after
``max_hold_bars`` bars is closed at market.

Fees: entries are post-only; take-profit limits can be taker when marketable. Stops,
time limits and fallback exits use market orders. Opening orders include current positions and reserved orders in the shared Runtime exposure check.
``max_equivalent_leverage`` caps notional against current equity; ``max_total_exposure_fraction``
is the strategy occupancy measurement, not an editable risk limit.

Backtest note: AlgoRover backtests fill a resting limit order as soon as a bar's range touches its price,
without queueing. Real maker fills can come later or not at all; simulated returns are not live evidence.
"""

from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import NonNegativeInt
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import LiquiditySide
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "lark"

ROLE_TAKE_PROFIT = "take profit"
ROLE_STOP = "stop-loss"
ROLE_TIME_LIMIT = "time limit"
ROLE_FALLBACK = "fallback close"


class LarkConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Settings for Lark.

    streak
        Number of consecutive lower (higher) closes that triggers a bid (an ask).
    entry_offset_pct / take_profit_pct
        Entry distance below/above the last close and take-profit distance from the entry, in percent.
    entry_ttl_bars
        Cancel an unfilled entry order after this many bars.
    max_hold_bars
        Close a position at market this many bars after the entry. 0 disables the time limit.
    stop_loss_pct
        Distance of the mandatory stop-market order from entry, strictly between 0 and 100 percent.
    requote_ticks
        Move a resting order only when its target price changed by at least this many price increments.
    resize_pct
        Re-post a resting entry order when account equity moved its target size by more than this percent.
    allow_long / allow_short
        Which entry side is quoted.
    warmup_days
        Bars requested on start to seed the indicators.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    streak: PositiveInt = 3
    entry_offset_pct: NonNegativeFloat = 0.2
    take_profit_pct: PositiveFloat = 0.4
    entry_ttl_bars: NonNegativeInt = 5
    max_hold_bars: NonNegativeInt = 120
    stop_loss_pct: PositiveFloat = 2.0
    requote_ticks: PositiveInt = 1
    resize_pct: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 1


class Lark(Strategy):
    """Lark: after a streak of falling (rising) closes, a maker bid (ask) just beyond the last close."""

    DYNAMIC_TAKE_PROFIT = False
    KEEP_ENTRIES_IN_POSITION = False
    STICKY_ENTRIES = True

    def __init__(self, config: LarkConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if not 1.0 <= config.leverage <= 125.0:
            raise ValueError("leverage must be between 1 and 125")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0 and 100")
        if not 0.0 <= config.entry_offset_pct < 100.0 or not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("entry offset and take profit must produce positive prices on both sides")
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must match instrument_id")
        if not (config.allow_long or config.allow_short):
            raise ValueError("at least one of allow_long / allow_short must be true")
        self.instrument: Instrument | None = None
        self._init_signal(config)
        self._reset_core()

    # ------------------------------------------------------------------ signal

    def _init_signal(self, config) -> None:
        pass

    def _reset_signal(self) -> None:
        self._prev_close = None
        self._up = 0
        self._down = 0

    def _on_bar_signal(self, bar: Bar) -> None:
        close = bar.close.as_double()
        if self._prev_close is not None:
            if close > self._prev_close:
                self._up, self._down = self._up + 1, 0
            elif close < self._prev_close:
                self._up, self._down = 0, self._down + 1
            else:
                self._up = self._down = 0
        self._prev_close = close

    def _ready(self) -> bool:
        return self._prev_close is not None

    def _entry_levels(self) -> list:
        if self._in_position() or self._last_close is None:
            return []
        offset = self._last_close * self.config.entry_offset_pct / 100.0
        if self._down >= self.config.streak:
            return [(1, self._last_close - offset, 1.0, "bid")]
        if self._up >= self.config.streak:
            return [(-1, self._last_close + offset, 1.0, "ask")]
        return []

    def _take_profit_target(self, position, direction: int, entry: float):
        return entry * (1.0 + direction * self.config.take_profit_pct / 100.0)

    def _describe(self) -> str:
        return (f"Lark on {self.config.bar_type}: streak {self.config.streak}, offset {self.config.entry_offset_pct:g}%, "
                f"take profit {self.config.take_profit_pct:g}%, entry TTL {self.config.entry_ttl_bars} bars, "
                f"time limit {self.config.max_hold_bars} bars")

    # ------------------------------------------------------------------ lifecycle

    def _reset_core(self) -> None:
        self._last_close: float | None = None
        self._entries: dict = {}      # client_order_id -> (direction, key)
        self._entry_age: dict = {}    # client_order_id -> bars since posted
        self._exits: dict = {}        # client_order_id -> role
        self._tp_order_id = None
        self._exit_quantity = 0.0
        self._position_bars = 0
        self._closing = False
        self._stopping = False
        self._faulted = False
        self._round_trips = 0
        self._warned: set[str] = set()
        self._reset_signal()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if self._in_position():
            self._faulted = True
            self._close_at_market(ROLE_FALLBACK)
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)
        self.log.info(self._describe())

    def on_stop(self) -> None:
        self._stopping = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.log.info(f"Stopped after {self._round_trips} completed round trips")

    def on_reset(self) -> None:
        self._reset_core()

    # ------------------------------------------------------------------ data

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._last_close = data.close.as_double()
            self._on_bar_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type:
            return
        self._last_close = bar.close.as_double()
        self._on_bar_signal(bar)
        if self.instrument is None or not self._ready():
            return
        self._age_entries()
        if self._in_position():
            self._position_bars += 1
            if self.config.max_hold_bars and self._position_bars >= self.config.max_hold_bars and not self._closing:
                self._close_at_market(ROLE_TIME_LIMIT)
                return
            if self._closing:
                return
            if self.DYNAMIC_TAKE_PROFIT:
                self._refresh_take_profit()
            if self.KEEP_ENTRIES_IN_POSITION:
                self._quote()
            return
        if self._closing:
            return
        self._quote()

    # ------------------------------------------------------------------ quoting

    def _age_entries(self) -> None:
        ttl = int(getattr(self.config, "entry_ttl_bars", 0) or 0)
        for order_id in list(self._entry_age):
            self._entry_age[order_id] += 1
            if ttl and self._entry_age[order_id] >= ttl:
                order = self.cache.order(order_id)
                if order is not None and order.is_open and not order.is_pending_cancel:
                    self.cancel_order(order)

    def _quote(self) -> None:
        """Rest, move or cancel post-only entry orders so they match the strategy's desired levels."""
        assert self.instrument is not None
        if not self._ready() or self._last_close is None or self._stopping or self._faulted or self._closing:
            return
        tick = float(self.instrument.price_increment)
        desired: dict = {}
        for direction, raw, fraction, key in self._entry_levels():
            if (direction > 0 and not self.config.allow_long) or (direction < 0 and not self.config.allow_short):
                continue
            raw = min(raw, self._last_close - tick) if direction > 0 else max(raw, self._last_close + tick)
            if raw <= 0:
                continue
            desired[key] = (direction, self.instrument.make_price(raw), fraction)
        working: dict = {}
        pending: set = set()
        for order_id, (direction, key) in list(self._entries.items()):
            order = self.cache.order(order_id)
            if order is None or order.is_closed:
                self._entries.pop(order_id, None)
                self._entry_age.pop(order_id, None)
                continue
            if order.is_inflight or order.is_pending_update or order.is_pending_cancel:
                pending.add(key)
                continue
            if key not in desired and not (self.STICKY_ENTRIES and not self._in_position()):
                self.cancel_order(order)
                pending.add(key)
                continue
            working[key] = order
        for key, (direction, price, fraction) in desired.items():
            order = working.get(key)
            if order is not None:
                if self.STICKY_ENTRIES:
                    continue
                target = self._entry_quantity(price.as_double(), fraction)
                if target is not None and abs(target.as_double() / order.quantity.as_double() - 1.0) > self.config.resize_pct / 100.0:
                    self.cancel_order(order)
                    continue
                if abs(order.price.as_double() - price.as_double()) + 1e-12 >= self.config.requote_ticks * tick:
                    self.modify_order(order, price=price)
                continue
            if key in pending:
                continue
            self._post_entry(direction, price, fraction, key)

    def _post_entry(self, direction: int, price, fraction, key: str) -> None:
        quantity = self._entry_quantity(price.as_double(), fraction)
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
            price=price,
            post_only=True,
        )
        self._entries[order.client_order_id] = (direction, key)
        self._entry_age[order.client_order_id] = 0
        self.submit_order(order)

    def _entry_quantity(self, price: float, fraction=1.0):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
                strategy_size_multiplier=float(fraction),
            )
            quantity = round_order_quantity(
                raw_quantity=min(decision.raw_quantity, float(self.instrument.max_quantity))
                if self.instrument.max_quantity is not None else decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _cancel_entries(self) -> None:
        for order_id in list(self._entries):
            order = self.cache.order(order_id)
            if order is not None and order.is_open and not order.is_pending_cancel:
                self.cancel_order(order)

    # ------------------------------------------------------------------ exits

    def _position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return positions[0] if positions else None

    def _place_exits(self) -> None:
        """Rest a take-profit limit (maker) and, if configured, a stop-market order for the whole position."""
        assert self.instrument is not None
        position = self._position()
        if position is None:
            return
        direction = 1 if position.signed_qty > 0 else -1
        quantity = position.quantity
        entry = float(position.avg_px_open)
        side = OrderSide.SELL if direction > 0 else OrderSide.BUY
        self._exit_quantity = quantity.as_double()
        target = self._take_profit_target(position, direction, entry)
        text = f"{'Long' if direction > 0 else 'Short'} {quantity} at {entry:.{self.instrument.price_precision}f}"
        if self.config.stop_loss_pct > 0:
            stop = self.instrument.make_price(entry * (1.0 - direction * self.config.stop_loss_pct / 100.0))
            order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
                trigger_price=stop, trigger_type=TriggerType.LAST_PRICE, reduce_only=True,
            )
            self._exits[order.client_order_id] = ROLE_STOP
            self.submit_order(order)
            text += f", stop {stop}"
        if not self._in_position() or self._closing or self._stopping:
            return
        if target is not None and target > 0:
            price = self.instrument.make_price(target)
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id, order_side=side, quantity=quantity, price=price, reduce_only=True,
            )
            self._exits[order.client_order_id] = ROLE_TAKE_PROFIT
            self._tp_order_id = order.client_order_id
            self.submit_order(order)
            text += f": take profit {price}"
        self.log.info(text)

    def _refresh_take_profit(self) -> None:
        if self._tp_order_id is None:
            return
        order = self.cache.order(self._tp_order_id)
        position = self._position()
        if order is None or position is None or not order.is_open or order.is_pending_update or order.is_pending_cancel:
            return
        direction = 1 if position.signed_qty > 0 else -1
        target = self._take_profit_target(position, direction, float(position.avg_px_open))
        if target is None or target <= 0:
            return
        price = self.instrument.make_price(target)
        if abs(order.price.as_double() - price.as_double()) + 1e-12 >= self.config.requote_ticks * float(self.instrument.price_increment):
            self.modify_order(order, price=price)

    def _cancel_exits(self, keep=None) -> None:
        for order_id in list(self._exits):
            if order_id == keep:
                continue
            self._exits.pop(order_id, None)
            order = self.cache.order(order_id)
            if order is not None and order.is_open and not order.is_pending_cancel:
                self.cancel_order(order)

    def _close_at_market(self, role: str) -> None:
        position = self._position()
        if position is None:
            return
        self._closing = True
        self._cancel_entries()
        for order_id, exit_role in list(self._exits.items()):
            if exit_role == ROLE_TAKE_PROFIT:
                order = self.cache.order(order_id)
                if order is not None and order.is_open and not order.is_pending_cancel:
                    self.cancel_order(order)
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if position.signed_qty > 0 else OrderSide.BUY,
            quantity=position.quantity,
            reduce_only=True,
        )
        self._exits[order.client_order_id] = role
        self.submit_order(order)
        self.log.info(f"Closing {position.quantity} at market ({role})")

    # ------------------------------------------------------------------ events

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._position_bars = 0
        self._closing = False
        self._on_position_opened_signal(event)
        if self.KEEP_ENTRIES_IN_POSITION:
            self._quote()
        else:
            self._cancel_entries()
        self._place_exits()

    def on_position_changed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._closing:
            return
        if abs(abs(float(event.signed_qty)) - self._exit_quantity) > 1e-12:
            self._cancel_exits()
            self._tp_order_id = None
            self._place_exits()
            if self.KEEP_ENTRIES_IN_POSITION:
                self._quote()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._round_trips += 1
        self._closing = False
        self._position_bars = 0
        self._exit_quantity = 0.0
        self._tp_order_id = None
        self._cancel_exits()
        self._on_position_closed_signal(event)
        # Re-enter only on a new bar, after exit/cancel callbacks have settled.

    def on_order_accepted(self, event) -> None:
        if event.client_order_id in self._entries and not self.KEEP_ENTRIES_IN_POSITION and (self._in_position() or self._closing or self._stopping or self._faulted):
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)  # accepted after a fill on the other side

    def on_order_filled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        liquidity = "maker" if event.liquidity_side == LiquiditySide.MAKER else "taker"
        order_id = event.client_order_id
        if order_id in self._exits:
            role = self._exits[order_id]
            self.log.info(f"{role.capitalize()} fill {event.last_qty} at {event.last_px} ({liquidity})")
            order = self.cache.order(order_id)
            if order is not None and order.is_closed:
                self._cancel_exits(keep=order_id)
            return
        if order_id in self._entries:
            self._on_entry_fill_signal(event)
            self.log.info(f"Entry fill {event.last_qty} at {event.last_px} ({liquidity})")

    def on_order_canceled(self, event) -> None:
        self._entries.pop(event.client_order_id, None)
        self._entry_age.pop(event.client_order_id, None)
        role = self._exits.pop(event.client_order_id, None)
        if role == ROLE_STOP and self._in_position() and not self._closing and not self._stopping:
            self._faulted = True
            self._close_at_market(ROLE_FALLBACK)

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_order_rejected(self, event) -> None:
        order_id = event.client_order_id
        if order_id in self._entries:
            self._entries.pop(order_id, None)
            self._entry_age.pop(order_id, None)
            if not getattr(event, "due_post_only", False):
                self._warn_once("entry-rejected", f"Entry order rejected: {event.reason}")
            return
        self._exit_failed(order_id)

    def _exit_failed(self, order_id) -> None:
        role = self._exits.pop(order_id, None)
        if order_id == self._tp_order_id:
            self._tp_order_id = None
        if role is not None and self._in_position():
            self._faulted = True
            if not self._closing and not self._stopping:
                self._close_at_market(ROLE_FALLBACK)
            else:
                self.log.error("Exit failed; new entries remain blocked for Runtime reconciliation")

    def on_order_modify_rejected(self, event) -> None:
        self.log.debug(f"Order could not be moved: {event.reason}")

    def on_order_denied(self, event) -> None:
        self._entries.pop(event.client_order_id, None)
        self._entry_age.pop(event.client_order_id, None)
        self._exit_failed(event.client_order_id)

    # ------------------------------------------------------------------ helpers

    def _in_position(self) -> bool:
        return self._position() is not None

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.log.warning(message)

    # default no-op signal hooks (strategies override what they need)

    def _on_position_opened_signal(self, event) -> None:
        pass

    def _on_position_closed_signal(self, event) -> None:
        pass

    def _on_entry_fill_signal(self, event) -> None:
        pass
