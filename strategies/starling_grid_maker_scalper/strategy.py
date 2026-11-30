"""Starling: post-only entries on the nearest lines of a fixed percent grid anchored at the UTC day open.

Shared maker-scalper execution core (Strategy Refactor V3): post-only openings sized by the shared
capital_fraction_decision from Runtime current equity, open position and reserved opening orders; a reduce-only
maker take-profit and a mandatory reduce-only stop-market on every position; a mandatory holding-time limit;
a fault latch that halts openings and closes reduce-only after a rejected or denied opening; a restart guard
that closes an untracked position reduce-only. Backtests fill resting limit orders on a bar touch without
queueing, so live maker fills are fewer and later.

Opening pairs are tracked locally. The second leg waits for the first to rest and is retried only when
Runtime explicitly denies it before forwarding it to the venue because the first leg is unconfirmed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import NonNegativeInt
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import LiquiditySide
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.model.orders import LimitOrder
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "starling-grid-maker-scalper"
MIN_STOP_LOSS_PCT = 0.5
MAX_STOP_LOSS_PCT = 50.0
ROLE_TAKE_PROFIT = "take profit"
ROLE_STOP = "stop-loss"
ROLE_TIME_LIMIT = "time limit"
ROLE_FALLBACK = "fallback close"
ROLE_FAULT = "execution fault close"
ROLE_RESTART = "restart close"
ENTRY_PAIR_TIMER = "starling-entry-pair"
ENTRY_PAIR_FIRST_ATTEMPT = "starling-entry-pair-first-attempt"
ENTRY_PAIR_RETRY_INTERVAL = timedelta(seconds=5)
# Allow one normal Runtime reconciliation cycle (60s) plus time to submit and receive the reply.
ENTRY_PAIR_TIMEOUT_NS = 75_000_000_000


@dataclass
class _PendingEntryPair:
    first_id: ClientOrderId
    second_direction: int
    second_key: str
    second_price: Price
    quantity: Quantity
    deadline_ns: int
    second_id: ClientOrderId | None = None


class StarlingGridMakerScalperConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Settings for Starling Day-Open Grid Maker Scalper.

    grid_step_pct
        Grid spacing in percent of the UTC day's first open; the lines sit at that open x (1 + k x grid_step_pct / 100).
    min_level_distance_pct
        A grid line closer than this percent to the last close is skipped in favour of the next one.
    take_profit_pct
        Take-profit distance from the entry, in percent.
    stop_loss_pct
        Distance of the reduce-only stop-market order from the average entry price, in percent. Required,
        between 0.5 and 50: every position rests a native stop.
    max_hold_bars
        Close a position at market (reduce-only) this many completed bars after the entry. Required.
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
    grid_step_pct: PositiveFloat = 0.5
    min_level_distance_pct: NonNegativeFloat = 0.1
    take_profit_pct: PositiveFloat = 0.4
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 120
    requote_ticks: PositiveInt = 1
    resize_pct: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Paired opening orders are managed by this strategy.


class StarlingGridMakerScalper(Strategy):
    """Starling: post-only entries on the nearest lines of a fixed percent grid anchored at the UTC day open."""

    DYNAMIC_TAKE_PROFIT = False
    KEEP_ENTRIES_IN_POSITION = False
    STICKY_ENTRIES = False

    def __init__(self, config: StarlingGridMakerScalperConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if not (config.allow_long or config.allow_short):
            raise ValueError("at least one of allow_long / allow_short must be true")
        if not MIN_STOP_LOSS_PCT <= config.stop_loss_pct <= MAX_STOP_LOSS_PCT:
            raise ValueError(f"stop_loss_pct must be between {MIN_STOP_LOSS_PCT:g} and {MAX_STOP_LOSS_PCT:g}")
        if config.max_hold_bars <= 0:
            raise ValueError("max_hold_bars must be greater than 0")
        if config.grid_step_pct > 20.0:
            raise ValueError("grid_step_pct must be at most 20")
        units = self._max_exposure_units(config)
        if units * config.order_fraction > config.max_total_exposure_fraction + 1e-9:
            raise ValueError(
                f"order_fraction x {units:g} concurrent opening units exceeds max_total_exposure_fraction"
            )
        maximum = config.max_equivalent_leverage if config.max_equivalent_leverage is not None else config.leverage
        if units * config.leverage * config.order_fraction > maximum + 1e-9:
            raise ValueError(
                f"leverage x order_fraction x {units:g} concurrent opening units exceeds max_equivalent_leverage"
            )
        self.instrument: Instrument | None = None
        self._init_signal(config)
        self._reset_core()

    @staticmethod
    def _max_exposure_units(config) -> float:
        """Concurrent opening exposure in order units: a resting bid and ask (one may fill before the other is cancelled)."""
        return 2.0 if config.allow_long and config.allow_short else 1.0

    # ------------------------------------------------------------------ lifecycle

    def _reset_core(self) -> None:
        self._last_close: float | None = None
        self._entries: dict = {}      # client_order_id -> (direction, key) of working opening orders
        self._entry_age: dict = {}    # client_order_id -> completed bars since posted
        self._pending_entry_pair: _PendingEntryPair | None = None
        self._cancel_on_accept: set[ClientOrderId] = set()
        self._exits: dict = {}        # client_order_id -> role
        self._tp_order_id = None
        self._exit_quantity = 0.0
        self._position_bars = 0
        self._closing = False
        self._exits_deferred = False
        self._faulted = False
        self._startup_checked = False
        self._round_trips = 0
        self._warned: set[str] = set()
        self._reset_signal()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)
        self.log.info(self._describe())

    def on_stop(self) -> None:
        self._clear_entry_pair()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.log.info(f"Stopped after {self._round_trips} completed round trips")

    def on_reset(self) -> None:
        self._clear_entry_pair()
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
        if self.instrument is None:
            return
        if not self._startup_checked:
            self._startup_checked = True
            if self._restart_guard():
                return
        if self._faulted:
            return
        if not self._ready():
            return
        self._age_entries()
        if self._in_position():
            self._position_bars += 1
            if self._position_bars >= self.config.max_hold_bars and not self._closing:
                self._close_at_market(ROLE_TIME_LIMIT)
                return
            if self._closing:
                return
            if not self._exits and not self._opening_fill_in_progress():
                self._exits_deferred = False
                self._place_exits()  # safety net: a position always rests its exits after a completed bar
            if self.DYNAMIC_TAKE_PROFIT:
                self._refresh_take_profit()
            if self.KEEP_ENTRIES_IN_POSITION:
                self._quote()
            return
        if self._closing:
            return
        self._quote()

    def _restart_guard(self) -> bool:
        """A position that exists before this run made any entry has no tracked exits: close it reduce-only."""
        position = self._position()
        if position is None or self._entries or self._exits:
            return False
        self._warn_once("restart", "Position found at start without tracked exits; closing it reduce-only")
        self.cancel_all_orders(self.config.instrument_id)
        self._close_at_market(ROLE_RESTART)
        return True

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
        """Rest, move or cancel post-only opening orders so they match the strategy's desired levels."""
        assert self.instrument is not None
        if self._last_close is None or self._faulted or self._pending_entry_pair is not None:
            return
        tick = float(self.instrument.price_increment)
        desired: dict = {}
        for direction, raw, multiplier, key in self._entry_levels():
            if (direction > 0 and not self.config.allow_long) or (direction < 0 and not self.config.allow_short):
                continue
            raw = min(raw, self._last_close - tick) if direction > 0 else max(raw, self._last_close + tick)
            if raw <= 0:
                continue
            desired[key] = (direction, self.instrument.make_price(raw), multiplier)
        desired_directions = {direction for direction, _, _ in desired.values()}
        working: dict = {}
        pending: set = set()
        resting_directions: set = set()
        for order_id, (direction, key) in list(self._entries.items()):
            order = self.cache.order(order_id)
            if order is None or order.is_closed:
                self._entries.pop(order_id, None)
                self._entry_age.pop(order_id, None)
                continue
            resting_directions.add(direction)
            if order.is_inflight or order.is_pending_update or order.is_pending_cancel:
                pending.add(key)
                continue
            sticky = self.STICKY_ENTRIES and not self._in_position() and -direction not in desired_directions
            if key not in desired and not sticky:
                self.cancel_order(order)
                pending.add(key)
                continue
            working[key] = order
        sizing_price = self._last_close  # one sizing price per cycle: paired bid/ask entries get the same quantity
        if len(desired_directions) == 2 and len(desired) == 2:
            self._quote_pair(desired, working, pending, sizing_price, tick)
            return
        for key, (direction, price, multiplier) in desired.items():
            order = working.get(key)
            if order is not None:
                if self.STICKY_ENTRIES:
                    continue
                if self._needs_resize(order, sizing_price, multiplier):
                    self.cancel_order(order)
                    continue
                if abs(order.price.as_double() - price.as_double()) + 1e-12 >= self.config.requote_ticks * tick:
                    self.modify_order(order, price=price)
                continue
            if key in pending:
                continue
            if -direction in resting_directions and -direction not in desired_directions:
                continue  # wait until the opposite-side opening order has ended before quoting this side
            self._post_entry(direction, price, multiplier, key, sizing_price=sizing_price)

    def _quote_pair(self, desired: dict, working: dict, pending: set, sizing_price: float, tick: float) -> None:
        """A bid and an ask quoted together rest as one OCO pair with the same quantity.

        The strategy submits and cancels each leg individually. If both fill before the cancellation lands,
        the equal quantities net the position down. A pair is moved together and re-posted together when a
        leg is missing or resized.
        """
        if pending:
            return
        legs = [working.get(key) for key in desired]
        if all(leg is not None for leg in legs):
            if any(self._needs_resize(leg, sizing_price, desired[key][2]) for key, leg in zip(desired, legs)):
                for leg in legs:
                    self.cancel_order(leg)
                return
            for key, leg in zip(desired, legs):
                price = desired[key][1]
                if abs(leg.price.as_double() - price.as_double()) + 1e-12 >= self.config.requote_ticks * tick:
                    self.modify_order(leg, price=price)
            return
        if any(leg is not None for leg in legs):
            for leg in legs:
                if leg is not None:
                    self.cancel_order(leg)  # a lone leg is re-posted with a new partner on the next cycle
            return
        self._post_pair([(direction, price, multiplier, key) for key, (direction, price, multiplier) in desired.items()], sizing_price)

    def _post_pair(self, legs: list, sizing_price: float) -> None:
        assert self.instrument is not None
        first = self._opening_quantity(legs[0][1].as_double(), legs[0][2], sizing_price=sizing_price)
        if first is None:
            return
        reserved = float(first) * legs[0][1].as_double() * float(self.instrument.multiplier)
        second = self._opening_quantity(legs[1][1].as_double(), legs[1][2], sizing_price=sizing_price, extra_reserved=reserved)
        if second is None:
            return
        self._submit_first_leg(legs, min(first, second))

    def _submit_first_leg(self, legs: list, quantity: Quantity) -> None:
        """Track the pair locally so a denied leg can be rebuilt with a fresh client order ID."""
        direction, price, _, key = legs[0]
        second_direction, second_price, _, second_key = legs[1]
        first = self._entry_limit(direction, price, key, quantity)
        self._pending_entry_pair = _PendingEntryPair(
            first.client_order_id, second_direction, second_key, second_price, quantity,
            self.clock.timestamp_ns() + ENTRY_PAIR_TIMEOUT_NS,
        )
        self.clock.set_timer(ENTRY_PAIR_TIMER, interval=ENTRY_PAIR_RETRY_INTERVAL, callback=self._advance_entry_pair)
        self.submit_order(first)

    def _advance_entry_pair(self, _event) -> None:
        pair = self._pending_entry_pair
        if pair is None:
            return
        first = self.cache.order(pair.first_id)
        if self._in_position() or (first is not None and (first.is_closed or float(first.filled_qty) > 0)):
            self._cancel_entries()
            return
        if self.clock.timestamp_ns() >= pair.deadline_ns:
            self._fault("Opening pair timed out waiting for both legs to be accepted")
            return
        if pair.second_id is not None or first is None or not first.is_open or first.is_pending_cancel:
            return
        second = self._entry_limit(pair.second_direction, pair.second_price, pair.second_key, pair.quantity)
        pair.second_id = second.client_order_id
        self.submit_order(second)

    def _clear_entry_pair(self) -> None:
        if self._pending_entry_pair is not None:
            self._pending_entry_pair = None
            for name in (ENTRY_PAIR_TIMER, ENTRY_PAIR_FIRST_ATTEMPT):
                if name in self.clock.timer_names:
                    self.clock.cancel_timer(name)

    def _is_pending_entry_leg(self, order_id: ClientOrderId) -> bool:
        pair = self._pending_entry_pair
        return pair is not None and order_id in (pair.first_id, pair.second_id)

    def _needs_resize(self, order, price: float, multiplier) -> bool:
        """True when account equity moved the managed target size of a resting entry beyond resize_pct."""
        if not isinstance(multiplier, float):
            return False
        try:
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price)
        except OrderSizingError:
            return False
        c = self.config
        target = snapshot.current_equity * c.leverage * c.order_fraction * multiplier / (price * float(self.instrument.multiplier))
        return abs(target / order.quantity.as_double() - 1.0) > c.resize_pct / 100.0

    def _post_entry(self, direction: int, price, multiplier, key: str, *, sizing_price: float | None = None) -> None:
        quantity = self._opening_quantity(price.as_double(), multiplier, sizing_price=sizing_price)
        if quantity is None:
            return
        self.submit_order(self._entry_limit(direction, price, key, quantity))

    def _entry_limit(self, direction: int, price: Price, key: str, quantity: Quantity) -> LimitOrder:
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
            price=price,
            post_only=True,
        )
        self._entries[order.client_order_id] = (direction, key)
        self._entry_age[order.client_order_id] = 0
        return order

    def _opening_quantity(self, price: float, multiplier, *, sizing_price: float | None = None, extra_reserved: float = 0.0):
        """Managed sizing for one opening order: shared capital decision, rounding, minimums and events.

        ``multiplier`` is a bounded strategy size multiplier (a float) or, for a netting flip, a tuple
        ``("flip", close_quantity)``: the new opposite position is sized through the shared decision with
        the existing position counted as gross exposure, then the close quantity is added to the order.
        ``sizing_price`` (default: the order price) is the price the quantity is computed at, so a bid and
        an ask quoted in the same cycle carry the same quantity and a second fill closes rather than flips.
        Minimums are validated at the order price. ``extra_reserved`` adds the rounded notional of an earlier
        leg submitted in the same order list, which the Runtime snapshot cannot see yet.
        """
        assert self.instrument is not None
        c = self.config
        close_quantity = 0.0
        size_multiplier = multiplier
        if isinstance(multiplier, tuple):
            close_quantity = float(multiplier[1])
            size_multiplier = 1.0
        contract = float(self.instrument.multiplier)
        basis = sizing_price if sizing_price is not None and sizing_price > 0 else price
        try:
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage, order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure + extra_reserved,
                price=basis, contract_multiplier=contract, strategy_size_multiplier=float(size_multiplier),
            )
            raw = decision.raw_quantity + close_quantity
            max_quantity = self.instrument.max_quantity
            if max_quantity is not None and raw > max_quantity.as_double():
                raw = max_quantity.as_double()
            quantity = round_order_quantity(raw_quantity=raw, rounder=lambda value: self.instrument.make_qty(value, round_down=True))
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price, contract_multiplier=contract,
                min_quantity=float(self.instrument.min_quantity) if self.instrument.min_quantity is not None else None,
                min_notional=float(self.instrument.min_notional) if self.instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error)
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure + extra_reserved,
                "maximum_notional": decision.maximum_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": float(quantity),
            },
        )
        return quantity

    def _opening_fill_in_progress(self) -> bool:
        """True while an opening order of this strategy is partially filled and not yet closed."""
        for order_id in self._entries:
            order = self.cache.order(order_id)
            if order is not None and not order.is_closed and order.filled_qty.as_double() > 0:
                return True
        return False

    def _settle_exits(self) -> None:
        """Place (or re-place) the exits once no opening order is still filling, so exits match the final position."""
        if not self._exits_deferred or self._opening_fill_in_progress() or not self._in_position() or self._closing:
            return
        self._exits_deferred = False
        position = self._position()
        if self._exits and abs(abs(float(position.signed_qty)) - self._exit_quantity) <= 1e-12:
            return  # the working exits already cover this exact position
        self._cancel_exits()
        self._tp_order_id = None
        self._place_exits()

    def _cancel_entries(self) -> None:
        self._clear_entry_pair()
        for order_id in list(self._entries):
            order = self.cache.order(order_id)
            if order is not None and order.is_open and not order.is_pending_cancel:
                self.cancel_order(order)
            elif order is None or not order.is_closed:
                self._cancel_on_accept.add(order_id)

    # ------------------------------------------------------------------ exits

    def _position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return positions[0] if positions else None

    def _place_exits(self) -> None:
        """Rest a reduce-only take-profit limit (maker) and a reduce-only stop-market for the whole position."""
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
        if target is not None and target > 0:
            price = self.instrument.make_price(target)
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id, order_side=side, quantity=quantity, price=price, reduce_only=True,
            )
            self._exits[order.client_order_id] = ROLE_TAKE_PROFIT
            self._tp_order_id = order.client_order_id
            self.submit_order(order)
            text += f": take profit {price}"
        stop = self.instrument.make_price(entry * (1.0 - direction * self.config.stop_loss_pct / 100.0))
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
            trigger_price=stop, trigger_type=TriggerType.LAST_PRICE, reduce_only=True,
        )
        self._exits[order.client_order_id] = ROLE_STOP
        self.submit_order(order)
        self.log.info(text + f", stop {stop}")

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
        """Cancel every live exit order, including ones still in flight, so no two take-profits can work at once."""
        for order_id in list(self._exits):
            if order_id == keep:
                continue
            order = self.cache.order(order_id)
            if order is not None and not order.is_closed and not order.is_pending_cancel:
                self.cancel_order(order)

    def _close_at_market(self, role: str) -> None:
        """Cancel openings and the take-profit, then close the actual position with a reduce-only market order."""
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

    def _fault(self, reason: str) -> None:
        """Latch: no new openings until reset; cancel resting openings and close any position reduce-only."""
        if self._faulted:
            return
        self._faulted = True
        self.log.error(f"Execution fault: {reason}; new openings are halted until the strategy is reset")
        self._cancel_entries()
        if self._in_position() and not self._closing:
            self._close_at_market(ROLE_FAULT)

    # ------------------------------------------------------------------ events

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._position_bars = 0
        self._closing = False
        self._on_position_opened_signal(event)
        if self.KEEP_ENTRIES_IN_POSITION and not self._faulted:
            self._quote()
        else:
            self._cancel_entries()
        self._exits_deferred = True
        self._settle_exits()

    def on_position_changed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._closing:
            return
        if abs(float(event.signed_qty)) > self._exit_quantity + 1e-12:
            # another opening fill arrived (scale-in or a fill before the cancel): cover the whole position again,
            # but only after the filling order has ended so no two take-profits can fill against one position
            self._exits_deferred = True
            self._settle_exits()
            if self.KEEP_ENTRIES_IN_POSITION and not self._faulted:
                self._quote()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._round_trips += 1
        self._closing = False
        self._exits_deferred = False
        self._position_bars = 0
        self._exit_quantity = 0.0
        self._tp_order_id = None
        self._cancel_exits()
        self._on_position_closed_signal(event)
        # New openings are quoted on the next completed bar, never in the middle of the bar that closed this one.

    def on_order_accepted(self, event) -> None:
        order_id = event.client_order_id
        if order_id not in self._entries:
            return
        blocked = (order_id in self._cancel_on_accept or self._faulted
                   or (not self.KEEP_ENTRIES_IN_POSITION and (self._in_position() or self._closing)))
        if blocked:
            order = self.cache.order(order_id)
            if order is not None and order.is_open and not order.is_pending_cancel:
                self.cancel_order(order)  # accepted after a fill on the other side or after a fault
            return
        pair = self._pending_entry_pair
        if pair is None:
            return
        if order_id == pair.second_id:
            self._clear_entry_pair()
        elif (order_id == pair.first_id and pair.second_id is None
              and ENTRY_PAIR_FIRST_ATTEMPT not in self.clock.timer_names):
            # Let Runtime process the accept event before submitting the second leg.
            self.clock.set_time_alert_ns(
                ENTRY_PAIR_FIRST_ATTEMPT, self.clock.timestamp_ns() + 1, callback=self._advance_entry_pair,
            )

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
            if self._pending_entry_pair is not None or len(self._entries) > 1:
                self._cancel_entries()  # The paired entries use individual orders without linked IDs.
            self._on_entry_fill_signal(event)
            self.log.info(f"Entry fill {event.last_qty} at {event.last_px} ({liquidity})")
            position = self._position()
            if position is not None and self._entries[order_id][0] * position.signed_qty < 0:
                # the other OCO leg filled before its cancel landed: re-size the exits to the smaller position
                self._exits_deferred = True
            self._settle_exits()

    def on_order_canceled(self, event) -> None:
        order_id = event.client_order_id
        was_entry = self._entries.pop(order_id, None) is not None
        self._entry_age.pop(order_id, None)
        self._exits.pop(order_id, None)
        self._cancel_on_accept.discard(order_id)
        if self._is_pending_entry_leg(order_id):
            self._cancel_entries()
        if was_entry:
            self._settle_exits()

    def on_order_expired(self, event) -> None:
        # Binance expires a post-only (GTX) order that would take liquidity: an expected maker outcome.
        self.on_order_canceled(event)

    def on_order_rejected(self, event) -> None:
        order_id = event.client_order_id
        self._cancel_on_accept.discard(order_id)
        if order_id in self._entries:
            self._entries.pop(order_id, None)
            self._entry_age.pop(order_id, None)
            if not getattr(event, "due_post_only", False):
                self._fault(f"opening order rejected: {event.reason}")
            elif self._is_pending_entry_leg(order_id):
                self._cancel_entries()
            return
        if order_id in self._exits:
            role = self._exits.pop(order_id)
            if order_id == self._tp_order_id:
                self._tp_order_id = None
            if self._in_position() and role in (ROLE_TAKE_PROFIT, ROLE_STOP):
                self.log.warning(f"{role.capitalize()} order rejected: {event.reason}; closing at market")
                self._close_at_market(ROLE_FALLBACK)
            elif self._in_position():
                self._fault(f"{role} order rejected: {event.reason}")
            return
        self.log.error(f"Order rejected: {event.reason}")

    def on_order_modify_rejected(self, event) -> None:
        self.log.debug(f"Order could not be moved: {event.reason}")

    def on_order_denied(self, event) -> None:
        order_id = event.client_order_id
        self._cancel_on_accept.discard(order_id)
        if order_id in self._entries:
            self._entries.pop(order_id, None)
            self._entry_age.pop(order_id, None)
            pair = self._pending_entry_pair
            if pair is not None and order_id == pair.second_id and event.reason == "order_unconfirmed":
                # This denial happened before forwarding the command. Any other outcome may have reached the venue.
                pair.second_id = None
                self.log.debug("Second entry is waiting for Runtime reconciliation")
                return
            self._fault(f"opening order denied before reaching the exchange: {event.reason}")
            return
        role = self._exits.pop(order_id, None)
        if role is not None and self._in_position() and not self._closing:
            self.log.warning(f"{role.capitalize()} order denied: {event.reason}; closing at market")
            self._close_at_market(ROLE_FALLBACK)

    # ------------------------------------------------------------------ helpers

    def _in_position(self) -> bool:
        return self._position() is not None

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.log.warning(message)

    # default no-op signal hooks (strategies override the ones they need)

    def _on_position_opened_signal(self, event) -> None:
        pass

    def _on_position_closed_signal(self, event) -> None:
        pass

    def _on_entry_fill_signal(self, event) -> None:
        pass

    # ------------------------------------------------------------------ signal

    DAY_NS = 86_400_000_000_000

    def _init_signal(self, config) -> None:
        pass

    def _reset_signal(self) -> None:
        self._day = None
        self._anchor = None  # first open of the current UTC day

    def _on_bar_signal(self, bar: Bar) -> None:
        day = (int(bar.ts_event) - 1) // self.DAY_NS  # bar timestamps are close times: the bar closing at midnight belongs to the old day
        if day != self._day:
            self._day = day
            self._anchor = bar.open.as_double()

    def _ready(self) -> bool:
        return self._anchor is not None and self._anchor > 0

    def _entry_levels(self) -> list:
        if self._in_position() or self._last_close is None:
            return []
        close, anchor = self._last_close, self._anchor
        step = anchor * self.config.grid_step_pct / 100.0
        gap = close * self.config.min_level_distance_pct / 100.0
        below = anchor + ((close - gap - anchor) // step) * step   # highest grid line at least gap under the close
        above = anchor - ((anchor - close - gap) // step) * step   # lowest grid line at least gap over the close
        return [(1, below, 1.0, "bid"), (-1, above, 1.0, "ask")]

    def _take_profit_target(self, position, direction: int, entry: float):
        return entry * (1.0 + direction * self.config.take_profit_pct / 100.0)

    def _describe(self) -> str:
        return (f"Starling on {self.config.bar_type}: day-open grid {self.config.grid_step_pct:g}%, min distance "
                f"{self.config.min_level_distance_pct:g}%, take profit {self.config.take_profit_pct:g}%, stop {self.config.stop_loss_pct:g}%, "
                f"time limit {self.config.max_hold_bars} bars")
