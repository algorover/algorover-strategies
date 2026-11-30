from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, PositionSide, TimeInForce
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "psar-ema-quantitative"

class _Ema:
    """Pine-compatible EMA seeded from the first source value."""

    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, source: float) -> float:
        if self.value is None:
            self.value = source
        else:
            self.value = self._alpha * source + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _ParabolicSar:
    """Parabolic SAR with the start, increment, and maximum used by Pine."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows[-2:])
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs[-2:])
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) > 2:
            self._highs.pop(0)
            self._lows.pop(0)
            self._closes.pop(0)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


@dataclass(frozen=True)
class _Signal:
    long_entry: bool
    short_entry: bool


class _SignalState:
    """Stateful translation of the source crossover and candle flags."""

    def __init__(self) -> None:
        self._previous_psar: float | None = None
        self._previous_ema: float | None = None
        self._previous_close: float | None = None
        self._previous_igc_low: float | None = None
        self._previous_irc_high: float | None = None
        self._previous_igc_flag = 0
        self._previous_irc_flag = 0
        self._previous_igc_candle1 = False
        self._previous_irc_candle1 = False
        self._previous_irc_candle = False
        self._cross_down_flag = 0
        self._cross_up_flag = 0
        self._igc_flag = 0
        self._irc_flag = 0
        self._irc_there = 0
        self._igc_there = 0
        self._valid_igc_low = 0
        self._valid_irc_high = 0
        self._igc_low: float | None = None
        self._irc_high: float | None = None

    @staticmethod
    def _crossunder(current_a: float, current_b: float, previous_a: float | None, previous_b: float | None) -> bool:
        return previous_a is not None and previous_b is not None and current_a < current_b and previous_a >= previous_b

    @staticmethod
    def _crossover(current_a: float, current_b: float, previous_a: float | None, previous_b: float | None) -> bool:
        return previous_a is not None and previous_b is not None and current_a > current_b and previous_a <= previous_b

    def update(self, *, open_: float, high: float, low: float, close: float, psar: float, ema: float) -> _Signal:
        cross_down = self._crossunder(psar, ema, self._previous_psar, self._previous_ema)
        cross_up = self._crossover(psar, ema, self._previous_psar, self._previous_ema)
        psar_crossed_below_close = self._crossunder(psar, close, self._previous_psar, self._previous_close)
        psar_crossed_above_close = self._crossover(psar, close, self._previous_psar, self._previous_close)
        cdown1 = cross_down and not psar_crossed_below_close
        cup1 = cross_up and not psar_crossed_above_close

        if cross_down and self._cross_down_flag == 0 and not psar_crossed_below_close:
            self._cross_down_flag = 1
        elif cross_down and self._cross_down_flag == 1:
            self._cross_down_flag = 0
        if self._cross_down_flag == 1 and close > open_ and self._igc_flag == 0:
            self._igc_flag = 1
        elif cross_down and self._igc_flag == 1:
            self._igc_flag = 0

        if cross_up and self._cross_up_flag == 0 and not psar_crossed_above_close:
            self._cross_up_flag = 1
        elif cross_down and self._cross_up_flag == 1:
            self._cross_up_flag = 0
        if self._cross_up_flag == 1 and close < open_ and self._irc_flag == 0:
            self._irc_flag = 1
        elif cross_up and self._cross_up_flag == 1:
            self._irc_flag = 0

        igc_candle1 = (self._igc_flag == 1 and self._previous_igc_flag == 0) or (cdown1 and close > open_)
        irc_candle1 = (self._irc_flag == 1 and self._previous_irc_flag == 0) or (cup1 and close < open_)

        if self._previous_irc_candle1 and self._irc_there == 0:
            self._irc_there = 1
        elif cross_down and self._irc_there == 1:
            self._irc_there = 0
        irc_candle = irc_candle1 and self._irc_there == 0
        if self._previous_igc_candle1 and self._igc_there == 0:
            self._igc_there = 1
        elif cross_up and self._igc_there == 1:
            self._igc_there = 0
        igc_candle = igc_candle1 and self._igc_there == 0

        if self._previous_irc_candle and self._valid_irc_high == 0:
            self._valid_irc_high = 1
        elif igc_candle and self._valid_irc_high == 1:
            self._valid_irc_high = 0
        if igc_candle and self._valid_igc_low == 0:
            self._valid_igc_low = 1
        elif irc_candle and self._valid_igc_low == 1:
            self._valid_igc_low = 0

        if igc_candle:
            self._igc_low = low
        if irc_candle:
            self._irc_high = high
        long_entry = self._crossunder(close, self._igc_low, self._previous_close, self._previous_igc_low) if self._igc_low is not None else False
        short_entry = self._crossover(close, self._irc_high, self._previous_close, self._previous_irc_high) if self._irc_high is not None else False
        long_entry = long_entry and self._valid_igc_low == 1
        short_entry = short_entry and self._valid_irc_high == 1

        self._previous_psar = psar
        self._previous_ema = ema
        self._previous_close = close
        self._previous_igc_low = self._igc_low
        self._previous_irc_high = self._irc_high
        self._previous_igc_flag = self._igc_flag
        self._previous_irc_flag = self._irc_flag
        self._previous_igc_candle1 = igc_candle1
        self._previous_irc_candle1 = irc_candle1
        self._previous_irc_candle = irc_candle
        return _Signal(long_entry=long_entry, short_entry=short_entry)


class PsarEmaQuantitativeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 30
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_max: PositiveFloat = 0.2
    take_profit_fraction: PositiveFloat = 0.32
    stop_loss_fraction: PositiveFloat = 0.16
    session_start: str = "09:15"
    session_end: str = "15:15"
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7673


class PsarEmaQuantitative(Strategy):
    """PSAR and EMA candle-state strategy translated from FMZ 452692.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1 BTC order maps to ``order_fraction``).
    After a complete entry fill, reduce-only take-profit and stop orders are placed for the
    filled quantity. An in-session position without a live exit order (for example after a
    restart or a partial exit fill) has them rebuilt from ``avg_px_open`` and the actual
    position quantity; a net position without a strategy position record is closed through
    a persistent exit latch (cancel open orders, keep closing reduce-only) until flat with
    nothing pending. Denied, rejected, canceled or expired orders release their tracking.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, actual-quantity exits,
    restart exit rebuild and exit latch.
    """

    def __init__(self, config: PsarEmaQuantitativeConfig) -> None:
        super().__init__(config)
        if config.sar_start > config.sar_max or config.sar_increment > config.sar_max:
            raise ValueError("SAR start and increment must not exceed SAR maximum")
        if config.take_profit_fraction >= 1.0 or config.stop_loss_fraction >= 1.0:
            raise ValueError("Exit fractions must be less than one")
        if config.stop_loss_fraction < 0.001:
            raise ValueError("stop_loss_fraction must be at least 0.001")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = _Ema(int(config.ema_period))
        self._sar = _ParabolicSar(float(config.sar_start), float(config.sar_increment), float(config.sar_max))
        self._signals = _SignalState()
        self._entry_order_ids: set[ClientOrderId] = set()
        self._exit_order_ids: set[ClientOrderId] = set()
        self._session_start = time.fromisoformat(config.session_start)
        self._session_end = time.fromisoformat(config.session_end)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.signal_bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        if not self._in_session(bar):
            self.cancel_all_orders(self.config.instrument_id)
            if not self.portfolio.is_flat(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if self._exit_pending or (in_position and not self._ensure_exits()):
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or self._entry_order_ids:
            return
        close = bar.close.as_double()
        if signal.long_entry:
            self._submit_entry(OrderSide.BUY, close)
        elif signal.short_entry:
            self._submit_entry(OrderSide.SELL, close)

    def _is_live(self, client_order_id: ClientOrderId) -> bool:
        order = self.cache.order(client_order_id)
        return order is not None and not order.is_closed

    def _ensure_exits(self) -> bool:
        """Keep reduce-only exits on the open position; False when it cannot be protected."""
        if any(self._is_live(cid) for cid in self._exit_order_ids):
            return True
        if any(self._is_live(cid) for cid in self._entry_order_ids):
            # Exits are placed once the entry order is completely filled.
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        position = positions[0]
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return False
        self._exit_order_ids.clear()
        side = OrderSide.BUY if position.side == PositionSide.LONG else OrderSide.SELL
        self._submit_exits(side, entry, position.quantity)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance(self, bar: Bar) -> _Signal:
        close = bar.close.as_double()
        ema = self._ema.update(close)
        psar = self._sar.update(bar.high.as_double(), bar.low.as_double(), close)
        if psar is None:
            return _Signal(False, False)
        return self._signals.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            psar=psar,
            ema=ema,
        )

    def _in_session(self, bar: Bar) -> bool:
        current = bar.ts_event / 1_000_000_000
        bar_open = datetime.fromtimestamp(current, tz=timezone.utc) - timedelta(hours=1)
        bar_time = bar_open.time()
        return self._session_start <= bar_time < self._session_end

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id in self._entry_order_ids:
            order = self.cache.order(event.client_order_id)
            if order is not None and not order.is_closed:
                return  # wait for the complete entry fill
            self._entry_order_ids.discard(event.client_order_id)
            quantity = order.filled_qty if order is not None else event.last_qty
            average = order.avg_px if order is not None and order.avg_px else None
            price = float(average) if average else event.last_px.as_double()
            self._submit_exits(event.order_side, price, quantity)
        elif event.client_order_id in self._exit_order_ids:
            self._exit_order_ids.discard(event.client_order_id)
            self.cancel_all_orders(self.config.instrument_id)

    def _release(self, event) -> None:
        self._entry_order_ids.discard(event.client_order_id)
        self._exit_order_ids.discard(event.client_order_id)

    def on_order_denied(self, event) -> None:
        self._release(event)

    def on_order_rejected(self, event) -> None:
        self._release(event)

    def on_order_canceled(self, event) -> None:
        self._release(event)

    def on_order_expired(self, event) -> None:
        self._release(event)

    def _submit_exits(self, entry_side: OrderSide, price: float, quantity) -> None:
        assert self.instrument is not None
        exit_side = OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        direction = 1.0 if entry_side == OrderSide.BUY else -1.0
        take_profit = self.instrument.make_price(price * (1.0 + direction * float(self.config.take_profit_fraction)))
        stop_loss = self.instrument.make_price(price * (1.0 - direction * float(self.config.stop_loss_fraction)))
        target = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=take_profit,
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=stop_loss,
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )
        self._exit_order_ids.update((target.client_order_id, stop.client_order_id))
        self.submit_order_list(self.order_factory.create_list([target, stop]))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._sar.reset()
        self._signals = _SignalState()
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
        self._exit_pending = False
