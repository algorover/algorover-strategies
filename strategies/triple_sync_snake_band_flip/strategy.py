from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-sync-snake-band-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class TripleSyncSnakeBandFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    base_period: PositiveInt = 14
    dynamic_lookback: PositiveInt = 100
    upper_band_ratio: PositiveFloat = 0.8
    lower_band_ratio: PositiveFloat = 0.2
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleSyncSnakeBandFlip(Strategy):
    """ADX, StochRSI and CCI snake-line dynamic band flip.

    FMZ index 4232 (Dynamic-Multi-Indicator-Trend-Recognition-Strategy-with-Triple-Sync-Analysis.md).
    Snake line = mean(ADX, stochRSI*100, CCI). Long on cross above lower dynamic band;
    short on cross below upper band. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    flip closes reduce-only first and opens the new side only in ``on_position_closed``
    once the account is flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: TripleSyncSnakeBandFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.base_period)
        self._plus_rma = _WilderRma(length)
        self._minus_rma = _WilderRma(length)
        self._adx_rma = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._rsi = RelativeStrengthIndex(length, ma_type=MovingAverageType.WILDER)
        self._rsi_window: deque[float] = deque(maxlen=length)
        self._typical: deque[float] = deque(maxlen=length)
        self._snake_hist: deque[float] = deque(maxlen=int(config.dynamic_lookback))
        self._prev_snake = 0.0
        self._prev_lower = 0.0
        self._prev_upper = 0.0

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
        signals = self._signals(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        long_sig, short_sig = signals
        return {"long": long_sig, "short": short_sig, "exit_long": False, "exit_short": False}

    def _cci(self, close: float, high: float, low: float) -> float | None:
        typical = (high + low + close) / 3.0
        self._typical.append(typical)
        if len(self._typical) < self._typical.maxlen:
            return None
        mean = sum(self._typical) / len(self._typical)
        mean_dev = sum(abs(v - mean) for v in self._typical) / len(self._typical)
        if mean_dev == 0.0:
            return 0.0
        return (typical - mean) / (0.015 * mean_dev)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_high is not None:
            up = max(high - self._prev_high, 0.0)
            down = max(self._prev_low - low, 0.0)  # type: ignore[operator]
            plus = self._plus_rma.update(up)
            minus = self._minus_rma.update(down)
            if plus is not None and minus is not None:
                dx = (
                    100.0 * abs(plus - minus) / (plus + minus)
                    if (plus + minus) > 0.0
                    else 0.0
                )
                adx_r = self._adx_rma.update(dx)
            else:
                adx_r = None
        else:
            adx_r = None
        self._prev_high = high
        self._prev_low = low
        self._rsi.update_raw(close)
        if not self._rsi.initialized or adx_r is None:
            return None
        rsi = float(self._rsi.value)
        self._rsi_window.append(rsi)
        if len(self._rsi_window) < self._rsi_window.maxlen:
            return None
        rsi_low = min(self._rsi_window)
        rsi_high = max(self._rsi_window)
        stoch_rsi = 0.5 if rsi_high == rsi_low else (rsi - rsi_low) / (rsi_high - rsi_low)
        cci = self._cci(close, high, low)
        if cci is None:
            return None
        snake = (adx_r + stoch_rsi * 100.0 + cci) / 3.0
        self._snake_hist.append(snake)
        if len(self._snake_hist) < self._snake_hist.maxlen:
            return None
        sh = max(self._snake_hist)
        sl = min(self._snake_hist)
        dr = sh - sl
        upper = sl + dr * float(self.config.upper_band_ratio)
        lower = sl + dr * float(self.config.lower_band_ratio)
        long_sig = self._prev_snake <= self._prev_lower and snake > lower
        short_sig = self._prev_snake >= self._prev_upper and snake < upper
        self._prev_snake = snake
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._adx_rma.reset()
        self._prev_high = None
        self._prev_low = None
        self._rsi.reset()
        self._rsi_window.clear()
        self._typical.clear()
        self._snake_hist.clear()
        self._prev_snake = 0.0
        self._prev_lower = 0.0
        self._prev_upper = 0.0
        self._exit_pending = False
        self._deferred_entry = None
