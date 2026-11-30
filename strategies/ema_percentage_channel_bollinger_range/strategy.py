from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-percentage-channel-bollinger-range"


class EmaPercentageChannelBollingerRangeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the EMA channel and Bollinger range strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    channel_percent: PositiveFloat = 1.0
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.75
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class EmaPercentageChannelBollingerRangeStrategy(Strategy):
    """Trade Bollinger re-entries while price remains inside an EMA channel.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the source fixed 1-unit size).
    An opposite entry no longer submits a double-size netting order: it closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The source ATR stop and Bollinger
    limit are re-anchored every bar, so they are kept but are not a loss bound; the added
    ``stop_loss_pct`` loss exit (not in the source) is measured from the actual average
    entry price (``avg_px_open``) on completed bars, so it is rebuilt after a restart. A
    hit cancels open orders and latches reduce-only closing until flat with nothing
    pending. The held side is read from the portfolio, not from local state.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaPercentageChannelBollingerRangeStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_multiplier)
        self._ema: float | None = None
        self._last_close: float | None = None
        self._previous_close: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._previous_channel_lower: float | None = None
        self._previous_channel_upper: float | None = None
        self._atr_rma: float | None = None
        self._position_direction = 0
        self._stop_price: float | None = None
        self._limit_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_indicators(high=high, low=low, close=close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        direction = 1 if is_long else -1 if is_short else 0
        if direction != self._position_direction:
            # Held side comes from the portfolio (fills, rejects and restarts).
            self._clear_position_state()
            self._position_direction = direction
        stop_hit = direction != 0 and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(direction != 0):
                self._clear_position_state()
                return
            direction = 0
        if not self._signals_ready():
            return

        channel_lower, channel_upper = self._channel_bounds(self._ema)
        entry_direction = self._entry_direction(
            previous_close=self._previous_close,
            close=close,
            previous_lower=self._previous_lower,
            lower=self.bollinger.lower,
            previous_upper=self._previous_upper,
            upper=self.bollinger.upper,
            channel_lower=channel_lower,
            channel_upper=channel_upper,
        )

        if direction != 0:
            should_close = self._risk_exit_reason(
                direction=direction,
                high=high,
                low=low,
                stop_price=self._stop_price,
                limit_price=self._limit_price,
            ) is not None or self._channel_exit(
                direction=direction,
                previous_close=self._previous_close,
                close=close,
                previous_channel_lower=self._previous_channel_lower,
                channel_lower=channel_lower,
                previous_channel_upper=self._previous_channel_upper,
                channel_upper=channel_upper,
            )
            if should_close:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_position_state()
                return
            if entry_direction == -direction:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (entry_direction, close, high, low)
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_position_state()
                return
        elif entry_direction != 0 and not self._has_pending():
            self._open(entry_direction, close, high, low)
            return

        self._refresh_dynamic_exits(high=high, low=low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(direction, price, high, low)

    def _open(self, direction: int, price: float, high: float, low: float) -> None:
        """Submit a sized entry and record the source exits from its signal bar."""
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        if not self._enter(side, price):
            return
        self._position_direction = direction
        self._refresh_dynamic_exits(high=high, low=low)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _update_indicators(self, *, high: float, low: float, close: float) -> None:
        """Advance all indicators while retaining the prior values needed by crosses."""
        if self.bollinger.initialized:
            self._previous_lower = self.bollinger.lower
            self._previous_upper = self.bollinger.upper

        previous_ema = self._ema
        if previous_ema is not None:
            self._previous_channel_lower, self._previous_channel_upper = self._channel_bounds(previous_ema)

        prior_close = self._last_close
        true_range = self._true_range(high=high, low=low, previous_close=prior_close)
        scaled_range = true_range * self.config.atr_multiplier
        if self._atr_rma is None:
            self._atr_rma = scaled_range / self.config.atr_period
        else:
            self._atr_rma = (
                scaled_range + (self.config.atr_period - 1) * self._atr_rma
            ) / self.config.atr_period

        alpha = 2.0 / (self.config.ema_length + 1.0)
        self._ema = close if previous_ema is None else alpha * close + (1.0 - alpha) * previous_ema
        self.bollinger.update_raw(close, close, close)
        self._previous_close = prior_close
        self._last_close = close

    def _signals_ready(self) -> bool:
        """Return whether current and previous values exist for every crossover."""
        return all(
            value is not None
            for value in (
                self._ema,
                self._previous_close,
                self._previous_lower,
                self._previous_upper,
                self._previous_channel_lower,
                self._previous_channel_upper,
                self._atr_rma,
            )
        ) and self.bollinger.initialized

    def _channel_bounds(self, ema: float | None) -> tuple[float, float]:
        """Return lower and upper EMA percentage bounds."""
        assert ema is not None
        offset = ema * self.config.channel_percent / 100.0
        return ema - offset, ema + offset

    @staticmethod
    def _entry_direction(
        *,
        previous_close: float | None,
        close: float,
        previous_lower: float | None,
        lower: float,
        previous_upper: float | None,
        upper: float,
        channel_lower: float,
        channel_upper: float,
    ) -> int:
        """Return 1 for long, -1 for short, or 0 for no source entry."""
        inside_channel = channel_lower < close < channel_upper
        if not inside_channel or previous_close is None:
            return 0
        if previous_lower is not None and previous_close <= previous_lower and close > lower:
            return 1
        if previous_upper is not None and previous_close >= previous_upper and close < upper:
            return -1
        return 0

    @staticmethod
    def _channel_exit(
        *,
        direction: int,
        previous_close: float | None,
        close: float,
        previous_channel_lower: float | None,
        channel_lower: float,
        previous_channel_upper: float | None,
        channel_upper: float,
    ) -> bool:
        """Match the source cross-based close outside the EMA channel."""
        if previous_close is None:
            return False
        if direction == 1 and previous_channel_lower is not None:
            return previous_close >= previous_channel_lower and close < channel_lower
        if direction == -1 and previous_channel_upper is not None:
            return previous_close <= previous_channel_upper and close > channel_upper
        return False

    @staticmethod
    def _true_range(*, high: float, low: float, previous_close: float | None) -> float:
        """Return the Pine-compatible true range for one completed bar."""
        if previous_close is None:
            return high - low
        return max(high - low, abs(high - previous_close), abs(low - previous_close))

    @staticmethod
    def _risk_exit_reason(
        *,
        direction: int,
        high: float,
        low: float,
        stop_price: float | None,
        limit_price: float | None,
    ) -> str | None:
        """Return stop, limit, or None for exit levels active from the prior bar."""
        if stop_price is None or limit_price is None:
            return None
        if direction == 1:
            if low <= stop_price:
                return "stop"
            if high >= limit_price:
                return "limit"
        elif direction == -1:
            if high >= stop_price:
                return "stop"
            if low <= limit_price:
                return "limit"
        return None

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def _refresh_dynamic_exits(self, *, high: float, low: float) -> None:
        """Store the source stop and Bollinger limit for evaluation on the next bar."""
        if self._position_direction == 0 or self._atr_rma is None:
            return
        if self._position_direction == 1:
            self._stop_price = low - self._atr_rma
            self._limit_price = self.bollinger.upper
        else:
            self._stop_price = high + self._atr_rma
            self._limit_price = self.bollinger.lower

    def _clear_position_state(self) -> None:
        self._position_direction = 0
        self._stop_price = None
        self._limit_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._ema = None
        self._last_close = None
        self._previous_close = None
        self._previous_lower = None
        self._previous_upper = None
        self._previous_channel_lower = None
        self._previous_channel_upper = None
        self._atr_rma = None
        self._clear_position_state()
        self._exit_pending = False
        self._deferred_entry = None
