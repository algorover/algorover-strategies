from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-macd-cmf-tsi"


class _Sma:
    """Calculate a fixed-period simple moving average from closed-bar values."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


class _Ema:
    """Calculate Pine-style EMA values, seeded by the first available input."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _DoubleEma:
    """Apply two sequential EMAs and return the second smoothed value."""

    def __init__(self, first_period: int, second_period: int) -> None:
        self._first = _Ema(first_period)
        self._second = _Ema(second_period)

    def update(self, value: float) -> float:
        return self._second.update(self._first.update(value))

    def reset(self) -> None:
        self._first.reset()
        self._second.reset()


class _SignalState:
    """Reproduce the FMZ closed-bar indicators and return both signal directions."""

    def __init__(
        self,
        tenkan_period: int,
        kijun_period: int,
        senkou_b_period: int,
        chikou_offset: int,
        senkou_offset: int,
        macd_fast_period: int,
        macd_slow_period: int,
        macd_signal_period: int,
        cmf_period: int,
        tsi_long_period: int,
        tsi_short_period: int,
    ) -> None:
        history = max(tenkan_period, kijun_period, senkou_b_period)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=chikou_offset)
        self._span_a: deque[float] = deque(maxlen=senkou_offset)
        self._span_b: deque[float] = deque(maxlen=senkou_offset)
        self._ad_values: deque[float] = deque(maxlen=cmf_period)
        self._volumes: deque[float] = deque(maxlen=cmf_period)
        self._tenkan_period = tenkan_period
        self._kijun_period = kijun_period
        self._senkou_b_period = senkou_b_period
        self._fast = _Sma(macd_fast_period)
        self._slow = _Sma(macd_slow_period)
        self._signal = _Sma(macd_signal_period)
        self._tsi_change = _DoubleEma(tsi_long_period, tsi_short_period)
        self._tsi_abs_change = _DoubleEma(tsi_long_period, tsi_short_period)
        self._previous_close: float | None = None

    def _middle(self, period: int) -> float:
        highs = list(self._highs)[-period:]
        lows = list(self._lows)[-period:]
        return (max(highs) + min(lows)) / 2.0

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[bool, bool]:
        """Return ``(bullish, bearish)`` for the latest completed source bar."""
        previous_close = self._previous_close
        self._previous_close = close
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        prior_chikou_close = (
            self._closes[0] if len(self._closes) == self._closes.maxlen else None
        )
        tenkan = self._middle(self._tenkan_period) if len(self._highs) >= self._tenkan_period else None
        kijun = self._middle(self._kijun_period) if len(self._highs) >= self._kijun_period else None
        senkou_b = (
            self._middle(self._senkou_b_period)
            if len(self._highs) >= self._senkou_b_period
            else None
        )
        if tenkan is not None and kijun is not None:
            self._span_a.append((tenkan + kijun) / 2.0)
        if senkou_b is not None:
            self._span_b.append(senkou_b)
        displaced_a = self._span_a[0] if len(self._span_a) == self._span_a.maxlen else None
        displaced_b = self._span_b[0] if len(self._span_b) == self._span_b.maxlen else None

        fast = self._fast.update(close)
        slow = self._slow.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self._signal.update(macd) if macd is not None else None
        histogram = macd - signal if macd is not None and signal is not None else None

        ad = 0.0 if high == low else ((2.0 * close - low - high) / (high - low)) * volume
        self._ad_values.append(ad)
        self._volumes.append(volume)
        volume_sum = sum(self._volumes)
        cmf = (
            sum(self._ad_values) / volume_sum
            if len(self._volumes) == self._volumes.maxlen and volume_sum != 0.0
            else None
        )

        tsi = None
        if previous_close is not None:
            change = close - previous_close
            smoothed_change = self._tsi_change.update(change)
            smoothed_abs_change = self._tsi_abs_change.update(abs(change))
            if smoothed_abs_change != 0.0:
                tsi = 100.0 * smoothed_change / smoothed_abs_change

        ready = all(
            value is not None
            for value in (
                tenkan,
                kijun,
                prior_chikou_close,
                displaced_a,
                displaced_b,
                histogram,
                cmf,
                tsi,
            )
        )
        if not ready:
            return False, False

        cloud_high = max(displaced_a, displaced_b)
        cloud_low = min(displaced_a, displaced_b)
        bullish = bool(
            tenkan > kijun
            and close > prior_chikou_close
            and close > cloud_high
            and histogram > 0.0
            and cmf > 0.1
            and tsi > 0.0
        )
        bearish = bool(
            tenkan < kijun
            and close < prior_chikou_close
            and close < cloud_low
            and histogram < 0.0
            and cmf < -0.1
            and tsi < 0.0
        )
        return bullish, bearish

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._span_a.clear()
        self._span_b.clear()
        self._ad_values.clear()
        self._volumes.clear()
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self._tsi_change.reset()
        self._tsi_abs_change.reset()
        self._previous_close = None


class IchimokuMacdCmfTsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 10
    kijun_period: PositiveInt = 30
    senkou_b_period: PositiveInt = 52
    chikou_offset: PositiveInt = 26
    senkou_offset: PositiveInt = 26
    macd_fast_period: PositiveInt = 17
    macd_slow_period: PositiveInt = 28
    macd_signal_period: PositiveInt = 5
    cmf_period: PositiveInt = 8
    tsi_long_period: PositiveInt = 8
    tsi_short_period: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.11
    long_entry_enabled: bool = True
    short_entry_enabled: bool = True
    warmup_days: PositiveInt = 4


class IchimokuMacdCmfTsi(Strategy):
    """FMZ 433407 Ichimoku, MACD, CMF, and TSI combined strategy.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1 SOL maps to order_fraction 0.075065). A reversal closes reduce-only
    first and opens only once flat with no working orders; a reversal that
    cannot open before the next bar is dropped. The added ``stop_loss_pct`` is
    checked from the actual average fill on completed bars; a breach cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuMacdCmfTsiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            int(config.tenkan_period),
            int(config.kijun_period),
            int(config.senkou_b_period),
            int(config.chikou_offset),
            int(config.senkou_offset),
            int(config.macd_fast_period),
            int(config.macd_slow_period),
            int(config.macd_signal_period),
            int(config.cmf_period),
            int(config.tsi_long_period),
            int(config.tsi_short_period),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        bullish, bearish = self._advance(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if bullish:
            if self.config.long_entry_enabled and not is_long:
                if is_short:
                    self._reverse(OrderSide.BUY, close)
                else:
                    self._enter(OrderSide.BUY, close)
            elif not self.config.long_entry_enabled and is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif bearish:
            if self.config.short_entry_enabled and not is_short:
                if is_long:
                    self._reverse(OrderSide.SELL, close)
                else:
                    self._enter(OrderSide.SELL, close)
            elif not self.config.short_entry_enabled and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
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

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_reversal = None
        self._exit_pending = False
