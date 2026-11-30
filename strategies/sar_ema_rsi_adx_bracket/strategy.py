from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "sar-ema-rsi-adx-bracket"


class _Psar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._initialized = False

    def update_bar(
        self,
        high: float,
        low: float,
        close: float,
        prev_high: float,
        prev_low: float,
        prev_close: float,
        prev_prev_high: float | None = None,
        prev_prev_low: float | None = None,
    ) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            return
        if self._bar_index == 1:
            if close > prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = prev_high
                prev_ep = low
            self.sar = prev_sar + self.start * (prev_ep - prev_sar)
            self._initialized = True
        else:
            self.sar = self.next_bar_sar
            first_trend_bar = False
            if self.uptrend:
                if self.sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    self.sar = max(self.ep, high)
                    self.ep = low
                    self.af = self.start
            else:
                if self.sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    self.sar = min(self.ep, low)
                    self.ep = high
                    self.af = self.start
            if not first_trend_bar:
                if self.uptrend:
                    if high > self.ep:
                        self.ep = high
                        self.af = min(self.af + self.increment, self.maximum)
                elif low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self.increment, self.maximum)
            if self.uptrend:
                self.sar = min(self.sar, prev_low)
                if prev_prev_low is not None:
                    self.sar = min(self.sar, prev_prev_low)
            else:
                self.sar = max(self.sar, prev_high)
                if prev_prev_high is not None:
                    self.sar = max(self.sar, prev_prev_high)
        self.next_bar_sar = self.sar + self.af * (self.ep - self.sar)

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = self.start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._initialized = False


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _Adx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SarEmaRsiAdxBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    rsi_period: PositiveInt = 6
    rsi_long_threshold: PositiveFloat = 60.0
    rsi_short_threshold: PositiveFloat = 40.0
    ema_fast_period: PositiveInt = 2
    adx_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_threshold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_tp_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SarEmaRsiAdxBracket(Strategy):
    """SAR cross with EMA, RSI, and ADX filters plus ATR brackets.

    FMZ index 3840 (多因子趋势追踪量化策略). Long on ``crossover(close, sar)``
    with close>EMA(2), RSI>60, ADX>=30; mirrored short. Brackets at 1.5× and
    3× ATR (2:1 reward). Source ``period: 1d`` on ``1-DAY-LAST-EXTERNAL``.
    ``notional_fraction`` replaces Pine risk-based qty.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. The ATR bracket
    distances are captured at the signal and anchored to the actual average entry; after a
    restart they are rebuilt from the current ATR, and a net position without a strategy
    position record (or without a usable ATR) is closed. Bracket exits cancel open orders
    and latch reduce-only closes until actually flat with nothing pending (no entry on that
    path).
    """

    def __init__(self, config: SarEmaRsiAdxBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._psar = _Psar(config.psar_start, config.psar_increment, config.psar_maximum)
        self._ema = ExponentialMovingAverage(int(config.ema_fast_period))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._adx = _Adx(int(config.adx_length), int(config.adx_smooth))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_sar: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_prev_high: float | None = None
        self._prev_prev_low: float | None = None
        self._stop_dist = 0.0
        self._tp_dist = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Bracket levels use the ATR before this bar, as in the source.
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not in_position:
            self._clear_brackets()
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, atr = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._set_brackets(atr=atr)
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._set_brackets(atr=atr)
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_sar = self._prev_sar
        prev_high = self._prev_high
        prev_low = self._prev_low
        if prev_high is not None and prev_low is not None and prev_close is not None:
            self._psar.update_bar(
                high,
                low,
                close,
                prev_high,
                prev_low,
                prev_close,
                self._prev_prev_high,
                self._prev_prev_low,
            )
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._adx.update(high, low, close)
        self._atr.handle_bar(bar)
        if not (
            self._psar.initialized
            and self._ema.initialized
            and self._rsi.initialized
            and self._adx.initialized
            and self._atr.initialized
            and prev_close is not None
            and prev_sar is not None
        ):
            self._roll(high, low, close)
            return None
        sar = float(self._psar.sar)
        long_sig = (
            crossed_over(prev_close, prev_sar, close, sar)
            and close > self._ema.value
            and self._rsi.value > float(self.config.rsi_long_threshold)
            and self._adx.adx >= float(self.config.adx_threshold)
        )
        short_sig = (
            crossed_under(prev_close, prev_sar, close, sar)
            and close < self._ema.value
            and self._rsi.value < float(self.config.rsi_short_threshold)
            and self._adx.adx >= float(self.config.adx_threshold)
        )
        self._roll(high, low, close)
        if not trade:
            return False, False, 0.0
        return long_sig, short_sig, float(self._atr.value)

    def _roll(self, high: float, low: float, close: float) -> None:
        if self._psar.initialized:
            self._prev_sar = float(self._psar.sar)
        self._prev_prev_high = self._prev_high
        self._prev_prev_low = self._prev_low
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    def _set_brackets(self, *, atr: float) -> None:
        self._stop_dist = atr * float(self.config.atr_stop_mult)
        self._tp_dist = atr * float(self.config.atr_tp_mult)

    def _clear_brackets(self) -> None:
        self._stop_dist = 0.0
        self._tp_dist = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """ATR stop/take-profit from the actual average entry; unknown state exits."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_dist <= 0.0 or self._tp_dist <= 0.0:
            # Restart without bracket state: rebuild the distances from the current ATR.
            if not self._atr.initialized or float(self._atr.value) <= 0.0:
                return True
            self._set_brackets(atr=float(self._atr.value))
        if is_long:
            return low <= entry - self._stop_dist or high >= entry + self._tp_dist
        return high >= entry + self._stop_dist or low <= entry - self._tp_dist

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._psar.reset()
        self._ema.reset()
        self._rsi.reset()
        self._adx.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_sar = None
        self._prev_high = None
        self._prev_low = None
        self._prev_prev_high = None
        self._prev_prev_low = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
