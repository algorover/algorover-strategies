from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ema-atr-volatility-filter-flip"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded stop_loss_pct against the average fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class RsiEmaAtrVolatilityFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_lower_band: PositiveFloat = 45.0
    rsi_upper_band: PositiveFloat = 55.0
    ema_fast_length: PositiveInt = 5
    ema_slow_length: PositiveInt = 21
    atr_period: PositiveInt = 14
    atr_mult: PositiveFloat = 0.8
    volume_filter: bool = False
    volume_period: PositiveInt = 20
    volume_mult: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiEmaAtrVolatilityFilterFlip(Strategy):
    """EMA trend plus RSI pullback entries gated by ATR volatility expansion.

    FMZ index 4274 (Multi-Indicator-Volatility-Trading-RSI-EMA-ATR-Strategy.md).
  Long when fast EMA above slow EMA, RSI below 45, and ATR above SMA(ATR)*mult;
    short mirrors with RSI above 55. Optional volume filter defaults off. Closes
    opposite side before entry. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the
    account-balance ``notional_fraction``; reversals close reduce-only first and
    open only once flat; an added ``stop_loss_pct`` from the average fill (also
    covering a restarted position) latches reduce-only closes.
    """

    def __init__(self, config: RsiEmaAtrVolatilityFilterFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_lower_band >= config.rsi_upper_band:
            raise ValueError("rsi_lower_band must be below rsi_upper_band")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_period))
        self._atr_history: deque[float] = deque(maxlen=int(config.atr_period))
        self._volume_history: deque[float] = deque(maxlen=int(config.volume_period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # Risk exit runs before indicator readiness and pending-order checks.
        side = self._risk_guard(bar)
        if side is None or signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig:
            if side != 1:
                self._reverse_to(OrderSide.BUY, side, close)
        elif short_sig:
            if side != -1:
                self._reverse_to(OrderSide.SELL, side, close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _risk_guard(self, bar: Bar) -> int | None:
        """Run the exit latch and percent stop; return the side, or None while exiting."""
        side = self._current_side()
        if self._exit_pending:
            return None if self._latch_exit(side) else 0
        if side == 0:
            return 0
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or stop_breached(
            side=side, average_entry=float(positions[0].avg_px_open),
            high=bar.high.as_double(), low=bar.low.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        ):
            self._latch_exit(side)
            return None
        return side

    def _latch_exit(self, side: int) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse_to(self, target: OrderSide, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = None
        self._enter(target, price)

    def on_position_closed(self, event) -> None:
        pending = self._pending_reversal
        self._pending_reversal = None
        if pending is None or self._exit_pending:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._enter(*pending)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._ema_fast = _ema_next(self._ema_fast, close, int(self.config.ema_fast_length))
        self._ema_slow = _ema_next(self._ema_slow, close, int(self.config.ema_slow_length))
        self._rsi.update(close)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_history.append(atr_val)
        self._volume_history.append(volume)
        if not (
            self._ema_fast is not None
            and self._ema_slow is not None
            and self._rsi.initialized
            and atr_val is not None
            and len(self._atr_history) >= self._atr_history.maxlen
        ):
            return None
        atr_sma = sum(self._atr_history) / len(self._atr_history)
        volatility_ok = atr_val > atr_sma * float(self.config.atr_mult)
        volume_ok = True
        if self.config.volume_filter and len(self._volume_history) >= self._volume_history.maxlen:
            vol_sma = sum(self._volume_history) / len(self._volume_history)
            volume_ok = volume > vol_sma * float(self.config.volume_mult)
        trend_up = self._ema_fast > self._ema_slow
        trend_down = self._ema_fast < self._ema_slow
        rsi_val = self._rsi.value
        long_sig = (
            trend_up
            and rsi_val < float(self.config.rsi_lower_band)
            and volatility_ok
            and volume_ok
        )
        short_sig = (
            trend_down
            and rsi_val > float(self.config.rsi_upper_band)
            and volatility_ok
            and volume_ok
        )
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = None
        self._ema_fast = self._ema_slow = None
        self._atr_history.clear()
        self._volume_history.clear()
