from __future__ import annotations

import math
from collections import deque
from datetime import timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce, TriggerType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrBandExitStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.0
    ma_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    maker_offset_ticks: PositiveInt = 1
    maker_entry_wait_hours: PositiveInt = 3
    maker_exit_wait_hours: PositiveInt = 1
    breakout_lookback: PositiveInt = 12
    retest_wait_hours: PositiveInt = 6
    retest_tolerance_atr: PositiveFloat = 0.25
    breakout_invalidation_atr: PositiveFloat = 0.5
    entry_cooldown_hours: PositiveInt = 12
    same_zone_lock_hours: PositiveInt = 24
    same_zone_width_atr: PositiveFloat = 1.0


class AtrBandExitStrategy(Strategy):
    """Reverse r6: short the original bullish breakout/retest confirmation.

    Original signal selection, cooldown and sizing are retained. Entry sells
    and exit buys remain passive where possible. Short protection triggers
    above actual entry; the lowest-close ATR stop can only ratchet down.
    This is a separately simulated contrarian strategy, not negated PnL.
    """

    def __init__(self, config: AtrBandExitStrategyConfig) -> None:
        super().__init__(config)
        if config.atr_period < 2 or config.ma_period < 2:
            raise ValueError("Indicator periods must be at least 2")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._sma = SimpleMovingAverage(int(config.ma_period))
        self._previous_close: float | None = None
        self._previous_ma: float | None = None
        self._entry_price = 0.0
        self._lowest_close = 0.0
        self._trailing_stop = 0.0
        self._reset_order_state()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._advance_indicators(bar)
        self._last_close = float(bar.close)
        if self.portfolio.is_net_short(self.config.instrument_id):
            if self._entry_price <= 0.0:
                # A restart loses the trailing watermark. Exit conservatively,
                # including during indicator warmup, after old orders settle.
                self._force_exit = True
                self._exit_requested = True
                if self._working_order(self._exit_order_id) is not None:
                    return
                if self._has_pending_orders():
                    self.cancel_all_orders(self.config.instrument_id)
                    return
                self._try_exit()
                return
            self._sync_protection()
            self._try_exit()
        if signal is None:
            return
        close = float(signal["close"])
        self._last_close = close
        self._last_atr = float(signal["atr"])
        instrument_id = self.config.instrument_id
        if self.portfolio.is_net_short(instrument_id):
            entry = self._working_order(self._entry_order_id)
            if entry is not None:
                self._cancel_once(entry)
            # Protection remains active independently of normal maker exits.
            self._sync_protection()
            if self._trailing_exit_signal(close, self._last_atr) and not self._exit_requested:
                self.log.info(f"Exit reason=atr_trailing close={close:.8f} stop={self._trailing_stop:.8f}")
                self._exit_requested = True
            self._try_exit()
            return
        if self.portfolio.is_net_long(instrument_id):
            return
        entry = self._working_order(self._entry_order_id)
        if entry is not None:
            if close <= float(signal["ma"]) or close < self._active_entry_invalidation:
                self.log.info("Entry canceled: breakout support invalidated")
                self._cancel_once(entry)
            return
        if self._has_pending_orders():
            return
        self._reset_trade_state()
        self._consider_breakout_retest(signal, bar)

    def _advance_indicators(self, bar: Bar) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        # Build the reference exclusively from bars preceding the current bar.
        prior_high = max(self._range_highs) if len(self._range_highs) == int(self.config.breakout_lookback) else None
        self._range_highs.append(bar.high.as_double())
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        self._sma.update_raw(close)
        if not self._atr.initialized or not self._sma.initialized or prior_high is None:
            return None
        return {"close": close, "ma": float(self._sma.value),
                "atr": float(self._atr.value), "prior_high": prior_high}

    @staticmethod
    def _crossed_above(
        previous_close: float | None,
        previous_ma: float | None,
        close: float,
        ma_value: float,
    ) -> bool:
        return (
            previous_close is not None
            and previous_ma is not None
            and previous_close <= previous_ma
            and close > ma_value
        )

    def _trailing_exit_signal(self, close: float, atr_value: float) -> bool:
        if close <= 0.0 or atr_value <= 0.0:
            return False
        self._lowest_close = min(self._lowest_close, close) if self._lowest_close > 0.0 else close
        candidate = self._lowest_close + float(self.config.atr_multiplier) * atr_value
        self._trailing_stop = min(self._trailing_stop, candidate) if self._trailing_stop > 0.0 else candidate
        return close >= self._trailing_stop

    def _reset_trade_state(self) -> None:
        self._entry_price = 0.0
        self._lowest_close = 0.0
        self._trailing_stop = 0.0
        self._exit_requested = False
        self._force_exit = False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )


    def _enter_short(self, price: float, atr_value: float) -> None:
        passive = self._maker_price(price, OrderSide.SELL)
        if passive is None:
            return
        # Sell only after the original bullish confirmation has completed.
        # Keep the sell limit above the observed close, so post-only remains passive.
        # A reversed sell at the original lower buy limit would cross the market.
        raw = max(passive.as_double(), self._setup_level)
        tick = Decimal(str(self.instrument.price_increment.as_double()))
        units = (Decimal(str(raw)) / tick).to_integral_value(rounding=ROUND_CEILING)
        limit_price = self.instrument.make_price(float(units * tick))
        quantity = self._quantity(limit_price.as_double())
        if quantity is None:
            self._clear_setup()
            return
        now = self.clock.timestamp_ns()
        self._active_entry_invalidation = self._setup_level - float(self.config.breakout_invalidation_atr) * self._setup_atr
        self._last_attempt_level = self._setup_level
        self._last_attempt_atr = self._setup_atr
        self._last_attempt_ns = now
        self._cooldown_until_ns = now + int(self.config.entry_cooldown_hours) * 3_600_000_000_000
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id, order_side=OrderSide.SELL,
            quantity=quantity, price=limit_price, time_in_force=TimeInForce.GTD,
            expire_time=self.clock.utc_now() + timedelta(hours=int(self.config.maker_entry_wait_hours)),
            post_only=True, tags=["entry_maker", "breakout_retest", "reverse_short"],
        )
        self._entry_order_id = order.client_order_id
        self.log.info(f"Entry confirmed breakout_level={self._setup_level:.8f} maker_limit={limit_price} direction=reverse_short")
        self._clear_setup()
        self.submit_order(order)

    def _quantity(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        if not math.isfinite(float(current_equity)) or float(current_equity) <= 0.0:
            self.log.error("Cannot open a position without positive finite equity")
            return None
        try:
            decision = capital_fraction_decision(
                # Size from current marked equity, including accumulated PnL.
                # The managed sizing helper still enforces exposure and leverage caps.
                initial_capital=float(current_equity),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-retest-contrarian-short",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-retest-contrarian-short",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "leverage": decision.leverage,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._stopping = True
        if self.portfolio.is_net_short(self.config.instrument_id):
            self.log.info("Exit reason=strategy_stop execution=taker")
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._sma.reset()
        self._previous_close = None
        self._previous_ma = None
        self._reset_trade_state()
        self._reset_order_state()

    def _reset_order_state(self) -> None:
        self._entry_order_id = None
        self._exit_order_id = None
        self._exit_is_maker = False
        self._exit_requested = False
        self._force_exit = False
        self._last_close = 0.0
        self._last_atr = 0.0
        self._stopping = False
        self._cancel_requested = set()
        self._protective_order_id = None
        self._protective_triggered = False
        self._range_highs = deque(maxlen=int(self.config.breakout_lookback))
        self._cooldown_until_ns = 0
        self._last_attempt_ns = None
        self._last_attempt_level = 0.0
        self._last_attempt_atr = 0.0
        self._active_entry_invalidation = 0.0
        self._clear_setup()

    def _maker_price(self, reference: float, side: OrderSide):
        tick = Decimal(str(self.instrument.price_increment.as_double()))
        ref = Decimal(str(reference))
        offset = int(self.config.maker_offset_ticks)
        if side == OrderSide.BUY:
            units = (ref / tick).to_integral_value(rounding=ROUND_FLOOR) - offset
        else:
            units = (ref / tick).to_integral_value(rounding=ROUND_CEILING) + offset
        price = units * tick
        return self.instrument.make_price(float(price)) if price > 0 else None

    def _working_order(self, order_id):
        if order_id is None:
            return None
        order = self.cache.order(order_id)
        return order if order is not None and not order.is_closed else None

    def _cancel_once(self, order) -> None:
        order_id = order.client_order_id
        if order.is_closed or order_id in self._cancel_requested:
            return
        self._cancel_requested.add(order_id)
        self.cancel_order(order)

    def _try_exit(self) -> None:
        if self._stopping or not self._exit_requested or self._last_close <= 0.0:
            return
        if not self.portfolio.is_net_short(self.config.instrument_id):
            return
        if self._protective_triggered:
            return
        entry = self._working_order(self._entry_order_id)
        if entry is not None:
            self._cancel_once(entry)
            return
        outstanding = self._working_order(self._exit_order_id)
        if outstanding is not None:
            if self._force_exit and self._exit_is_maker:
                self._cancel_once(outstanding)
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return
        # Keep the exchange-native Quantity: float conversion plus round_down
        # can drop a size increment and leave an unintended residual position.
        if len(positions) == 1:
            quantity = positions[0].quantity
        else:
            total = sum((position.quantity.as_decimal() for position in positions), Decimal(0))
            quantity = Quantity.from_str(str(total))
        if quantity.as_double() <= 0.0:
            return
        if self._force_exit:
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
                tags=["exit_taker"],
            )
            self._exit_is_maker = False
            self.log.info("Exit execution=taker")
        else:
            limit_price = self._maker_price(self._last_close, OrderSide.BUY)
            if limit_price is None:
                return
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                price=limit_price,
                time_in_force=TimeInForce.GTD,
                expire_time=self.clock.utc_now() + timedelta(hours=int(self.config.maker_exit_wait_hours)),
                post_only=True,
                reduce_only=True,
                tags=["exit_maker"],
            )
            self._exit_is_maker = True
            self.log.info(f"Exit execution=maker limit={limit_price}")
        self._exit_order_id = order.client_order_id
        self.submit_order(order)

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = float(event.avg_px_open)
        self._lowest_close = self._entry_price
        self._trailing_stop = max(0.0, self._entry_price + float(self.config.atr_multiplier) * float(self._atr.value))
        self._protective_triggered = False
        self._sync_protection()

    def on_position_changed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._entry_price = float(event.avg_px_open)
            self._sync_protection()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        remaining_orders = [self._working_order(order_id) for order_id in
                            (self._entry_order_id, self._exit_order_id, self._protective_order_id)]
        # Disarm identifiers before cancellation callbacks can run synchronously.
        self._entry_order_id = None
        self._exit_order_id = None
        self._protective_order_id = None
        self._protective_triggered = False
        self._reset_trade_state()
        self._clear_setup()
        self._cooldown_until_ns = max(self._cooldown_until_ns,
            self.clock.timestamp_ns() + int(self.config.entry_cooldown_hours) * 3_600_000_000_000)
        for order in remaining_orders:
            if order is not None:
                self._cancel_once(order)

    def _on_order_unavailable(self, event) -> None:
        order_id = event.client_order_id
        self._cancel_requested.discard(order_id)
        if order_id == self._protective_order_id:
            self._protective_order_id = None
            self._protective_triggered = False
            if not self._stopping and self.portfolio.is_net_short(self.config.instrument_id):
                self.log.error(f"Native protection unavailable: {type(event).__name__}; reducing exposure")
                self._exit_requested = True
                self._force_exit = True
                self._try_exit()
        elif order_id == self._entry_order_id:
            self._entry_order_id = None
            self.log.info(f"Entry unavailable: {type(event).__name__}")
            self._try_exit()
        elif order_id == self._exit_order_id:
            was_maker = self._exit_is_maker
            self._exit_order_id = None
            if was_maker and self._exit_requested and not self._stopping:
                self._force_exit = True
                self.log.info(f"Exit maker unavailable: {type(event).__name__}; using taker for remainder")
                self._try_exit()
            elif not self._stopping:
                self.log.error(f"Market exit unavailable: {type(event).__name__}")

    def on_order_canceled(self, event) -> None:
        self._on_order_unavailable(event)

    def on_order_expired(self, event) -> None:
        self._on_order_unavailable(event)

    def on_order_rejected(self, event) -> None:
        self._on_order_unavailable(event)

    def on_order_denied(self, event) -> None:
        self._on_order_unavailable(event)

    def on_order_cancel_rejected(self, event) -> None:
        # Keep the original order tracked and permit another cancel attempt
        # on the next bar. A failed cancel is not an acknowledgment.
        self._cancel_requested.discard(event.client_order_id)
        self.log.error("Cancel rejected; original order remains tracked")

    def _clear_setup(self) -> None:
        self._setup_level = 0.0
        self._setup_atr = 0.0
        self._setup_started_ns = None

    def _can_attempt(self, level: float, now: int) -> bool:
        if now < self._cooldown_until_ns:
            return False
        if self._last_attempt_ns is not None:
            locked = now - self._last_attempt_ns < int(self.config.same_zone_lock_hours) * 3_600_000_000_000
            same_zone = abs(level - self._last_attempt_level) <= float(self.config.same_zone_width_atr) * self._last_attempt_atr
            if locked and same_zone:
                return False
        return True

    def _consider_breakout_retest(self, signal, bar) -> None:
        now = self.clock.timestamp_ns()
        close, ma, atr = float(signal["close"]), float(signal["ma"]), float(signal["atr"])
        if atr <= 0.0 or now < self._cooldown_until_ns:
            self._clear_setup()
            return
        if self._setup_started_ns is not None:
            invalid = self._setup_level - float(self.config.breakout_invalidation_atr) * self._setup_atr
            expired = now - self._setup_started_ns > int(self.config.retest_wait_hours) * 3_600_000_000_000
            if expired or close <= ma or bar.low.as_double() < invalid:
                self.log.info("Setup discarded: expired or breakout support failed")
                self._clear_setup()
                return
            # A breakout bar cannot simultaneously serve as its own retest.
            if now <= self._setup_started_ns:
                return
            touched = bar.low.as_double() <= self._setup_level + float(self.config.retest_tolerance_atr) * self._setup_atr
            reclaimed = close > self._setup_level and close > bar.open.as_double()
            if touched and reclaimed and self._can_attempt(self._setup_level, now):
                self._enter_short(close, atr)
            return
        level = float(signal["prior_high"])
        if close > ma and close > level and self._can_attempt(level, now):
            self._setup_level = level
            self._setup_atr = atr
            self._setup_started_ns = now
            self.log.info(f"Setup breakout level={level:.8f} expires_hours={self.config.retest_wait_hours}")

    def _position_quantity(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return None
        if len(positions) == 1:
            return positions[0].quantity
        return Quantity.from_str(str(sum((p.quantity.as_decimal() for p in positions), Decimal(0))))

    def _sync_protection(self) -> None:
        if self._stopping or self._force_exit or self._protective_triggered or self._entry_price <= 0.0:
            return
        quantity = self._position_quantity()
        if quantity is None or quantity.as_double() <= 0.0:
            return
        tick = Decimal(str(self.instrument.price_increment.as_double()))
        raw = Decimal(str(self._entry_price)) * (Decimal(1) + Decimal(str(self.config.stop_loss_pct)) / Decimal(100))
        trigger = self.instrument.make_price(float((raw / tick).to_integral_value(rounding=ROUND_CEILING) * tick))
        order = self._working_order(self._protective_order_id)
        if order is not None:
            total_quantity = Quantity.from_str(str(order.filled_qty.as_decimal() + quantity.as_decimal()))
            if order.is_open and not getattr(order, "is_pending_update", False) and (order.quantity != total_quantity or order.trigger_price != trigger):
                self.modify_order(order, quantity=total_quantity, trigger_price=trigger)
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY,
            quantity=quantity, trigger_price=trigger, trigger_type=TriggerType.LAST_PRICE,
            time_in_force=TimeInForce.GTC, reduce_only=True, tags=["protective_stop"],
        )
        self._protective_order_id = order.client_order_id
        self.log.info(f"Native protection submitted trigger={trigger} entry_fill={self._entry_price:.8f}")
        self.submit_order(order)

    def _mark_protective_trigger(self) -> None:
        if not self._protective_triggered:
            self.log.info("Exit reason=native_protective_stop execution=taker")
        self._protective_triggered = True
        self._exit_requested = True
        self._force_exit = True
        for order_id in (self._entry_order_id, self._exit_order_id):
            order = self._working_order(order_id)
            if order is not None:
                self._cancel_once(order)

    def on_order_triggered(self, event) -> None:
        if event.client_order_id == self._protective_order_id:
            self._mark_protective_trigger()

    def on_order_filled(self, event) -> None:
        if event.client_order_id == self._protective_order_id:
            self._mark_protective_trigger()

    def on_order_modify_rejected(self, event) -> None:
        if event.client_order_id == self._protective_order_id:
            self.log.error("Native protection update rejected; reducing exposure")
            self._exit_requested = True
            self._force_exit = True
            self._try_exit()
