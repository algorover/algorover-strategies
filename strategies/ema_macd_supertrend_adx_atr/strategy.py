from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineRma:
    """Calculate Pine-style RMA with an SMA seed and alpha equal to 1 / length."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = (value + (self.length - 1) * self.value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _PineEma:
    """Calculate Pine-style EMA with an SMA seed and alpha equal to 2 / (length + 1)."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


STRATEGY_SLUG = "ema-macd-supertrend-adx-atr"


class EmaMacdSupertrendAdxAtrStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults of FMZ strategy 446549."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 12
    slow_ema_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 15.0
    atr_length: PositiveInt = 14
    volatility_atr_length: PositiveInt = 20
    volatility_ratio: PositiveFloat = 0.5
    supertrend_atr_length: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.7
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.84


class EmaMacdSupertrendAdxAtrStrategy(Strategy):
    """Trade daily EMA crossings confirmed by MACD, ADX, and ATR conditions.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source sized 70 percent of the quote balance; the preset
    maps it to order_fraction 0.7 at leverage 1). An opposite confirmed crossing closes the
    open position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders, instead of one netting order that added
    the current size. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending.
    SuperTrend crossover exits are unchanged.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaMacdSupertrendAdxAtrStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._ema_fast = _PineEma(config.fast_ema_length)
        self._ema_slow = _PineEma(config.slow_ema_length)
        self._macd_signal = _PineEma(config.macd_signal_length)
        self._tr_rma = _PineRma(config.adx_length)
        self._plus_dm_rma = _PineRma(config.adx_length)
        self._minus_dm_rma = _PineRma(config.adx_length)
        self._plus_di_rma = _PineRma(config.adx_length)
        self._minus_di_rma = _PineRma(config.adx_length)
        self._adx_rma = _PineRma(config.adx_length)
        self._atr = _PineRma(config.atr_length)
        self._volatility_atr = _PineRma(config.volatility_atr_length)
        self._supertrend_atr = _PineRma(config.supertrend_atr_length)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_supertrend: float | None = None
        self._supertrend_upper: float | None = None
        self._supertrend_lower: float | None = None
        self._supertrend_direction: int | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        side, exit_long, exit_short = signals
        if side is not None:
            if (side == OrderSide.BUY and not is_long) or (side == OrderSide.SELL and not is_short):
                if in_position:
                    # Close the opposite position first; open only once actually flat.
                    self._deferred_entry = (side, close)
                    self.close_all_positions(trade_id, reduce_only=True)
                    return
                self._enter(side, close)
                return
        if (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(trade_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[OrderSide | None, bool, bool] | None:
        """Update all source series; return (entry side, exit long, exit short) when trading."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        previous_supertrend = self._previous_supertrend
        values = self._update_indicators(high=high, low=low, close=close)
        fast, slow, histogram, adx, atr, volatility_atr, supertrend = values
        if not trade or None in values:
            return None

        assert fast is not None and slow is not None and histogram is not None
        assert adx is not None and atr is not None and volatility_atr is not None
        assert supertrend is not None
        side = self._entry_side(
            fast=fast,
            slow=slow,
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            histogram=histogram,
            adx=adx,
            adx_threshold=self.config.adx_threshold,
            atr=atr,
            volatility_atr=volatility_atr,
            volatility_ratio=self.config.volatility_ratio,
        )
        exit_long, exit_short = self._exit_signals(
            close=close,
            supertrend=supertrend,
            previous_close=previous_close,
            previous_supertrend=previous_supertrend,
        )
        return side, exit_long, exit_short

    def _update_indicators(
        self,
        *,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None, float | None]:
        """Return EMA fast, EMA slow, MACD histogram, ADX, both ATR values, and SuperTrend."""
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        fast = self._ema_fast.update(close)
        slow = self._ema_slow.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self._macd_signal.update(macd)
        histogram = macd - signal if macd is not None and signal is not None else None

        plus_dm = max(high - self._previous_high, 0.0) if self._previous_high is not None else None
        minus_dm = max(self._previous_low - low, 0.0) if self._previous_low is not None else None
        smoothed_tr = self._tr_rma.update(true_range)
        smoothed_plus_dm = self._plus_dm_rma.update(plus_dm)
        smoothed_minus_dm = self._minus_dm_rma.update(minus_dm)
        plus_ratio = self._safe_ratio(smoothed_plus_dm, smoothed_tr)
        minus_ratio = self._safe_ratio(smoothed_minus_dm, smoothed_tr)
        plus_di_raw = self._plus_di_rma.update(plus_ratio)
        minus_di_raw = self._minus_di_rma.update(minus_ratio)
        plus_di = 100.0 * plus_di_raw if plus_di_raw is not None else None
        minus_di = 100.0 * minus_di_raw if minus_di_raw is not None else None
        dx = self._safe_ratio(
            abs(plus_di - minus_di) if plus_di is not None and minus_di is not None else None,
            plus_di + minus_di if plus_di is not None and minus_di is not None else None,
        )
        adx_raw = self._adx_rma.update(dx)
        adx = 100.0 * adx_raw if adx_raw is not None else None

        atr = self._atr.update(true_range)
        volatility_atr = self._volatility_atr.update(true_range)
        supertrend_atr = self._supertrend_atr.update(true_range)
        supertrend = self._update_supertrend(
            high=high,
            low=low,
            close=close,
            atr=supertrend_atr,
            previous_close=previous_close,
        )

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        self._previous_fast = fast
        self._previous_slow = slow
        self._previous_supertrend = supertrend
        return fast, slow, histogram, adx, atr, volatility_atr, supertrend

    @staticmethod
    def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
        if numerator is None or denominator is None or denominator == 0.0:
            return None
        return numerator / denominator

    def _update_supertrend(
        self,
        *,
        high: float,
        low: float,
        close: float,
        atr: float | None,
        previous_close: float | None,
    ) -> float | None:
        """Update the built-in Pine SuperTrend equivalent and return its active band."""
        if atr is None:
            return None
        midpoint = (high + low) / 2.0
        basic_upper = midpoint + self.config.supertrend_factor * atr
        basic_lower = midpoint - self.config.supertrend_factor * atr
        previous_upper = self._supertrend_upper
        previous_lower = self._supertrend_lower
        if previous_upper is None or previous_close is None or previous_close > previous_upper:
            upper = basic_upper
        else:
            upper = min(basic_upper, previous_upper)
        if previous_lower is None or previous_close is None or previous_close < previous_lower:
            lower = basic_lower
        else:
            lower = max(basic_lower, previous_lower)

        if self._supertrend_direction is None or previous_upper is None:
            direction = 1
        elif self._previous_supertrend == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self._supertrend_upper = upper
        self._supertrend_lower = lower
        self._supertrend_direction = direction
        return lower if direction < 0 else upper

    @staticmethod
    def _entry_side(
        *,
        fast: float,
        slow: float,
        previous_fast: float | None,
        previous_slow: float | None,
        histogram: float,
        adx: float,
        adx_threshold: float,
        atr: float,
        volatility_atr: float,
        volatility_ratio: float,
    ) -> OrderSide | None:
        """Return the source entry side when every confirmation is satisfied."""
        if previous_fast is None or previous_slow is None:
            return None
        trending = adx > adx_threshold
        volatile = atr > volatility_ratio * volatility_atr
        if fast > slow and previous_fast <= previous_slow and trending and volatile and histogram > 0.0:
            return OrderSide.BUY
        if fast < slow and previous_fast >= previous_slow and trending and volatile and histogram < 0.0:
            return OrderSide.SELL
        return None

    @staticmethod
    def _exit_signals(
        *,
        close: float,
        supertrend: float,
        previous_close: float | None,
        previous_supertrend: float | None,
    ) -> tuple[bool, bool]:
        """Return (close_long, close_short) using Pine crossunder and crossover rules."""
        if previous_close is None or previous_supertrend is None:
            return False, False
        close_long = close < supertrend and previous_close >= previous_supertrend
        close_short = close > supertrend and previous_close <= previous_supertrend
        return close_long, close_short

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for indicator in (
            self._ema_fast,
            self._ema_slow,
            self._macd_signal,
            self._tr_rma,
            self._plus_dm_rma,
            self._minus_dm_rma,
            self._plus_di_rma,
            self._minus_di_rma,
            self._adx_rma,
            self._atr,
            self._volatility_atr,
            self._supertrend_atr,
        ):
            indicator.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._previous_fast = None
        self._previous_slow = None
        self._previous_supertrend = None
        self._supertrend_upper = None
        self._supertrend_lower = None
        self._supertrend_direction = None
