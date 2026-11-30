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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "noro-sila-consensus-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * src + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _PineSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._window: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._window.append(src)
        if len(self._window) < self.period:
            return None
        self.value = sum(self._window) / self.period
        return self.value

    def reset(self) -> None:
        self._window.clear()
        self.value = None


class _PineWma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._window: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._window.append(src)
        if len(self._window) < self.period:
            return None
        weights = range(1, self.period + 1)
        self.value = sum(w * v for w, v in zip(weights, self._window, strict=True)) / sum(weights)
        return self.value

    def reset(self) -> None:
        self._window.clear()
        self.value = None


class _SourceRsi:
    def __init__(self, period: int) -> None:
        self._gain = _WilderRma(period)
        self._loss = _WilderRma(period)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is not None:
            change = close - self._prev
            gain = self._gain.update(max(change, 0.0))
            loss = self._loss.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                self.value = 100.0 if loss == 0.0 else 100.0 - 100.0 / (1.0 + gain / loss)
        self._prev = close
        return self.value

    def reset(self) -> None:
        self._gain.reset()
        self._loss.reset()
        self._prev = None
        self.value = None


class NoroSilaConsensusFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    uptrend_sensitivity: int = 5
    downtrend_sensitivity: int = 5
    use_wow: bool = True
    use_bma: bool = True
    use_bar_color: bool = True
    use_supertrend: bool = True
    use_di: bool = True
    use_tts: bool = True
    use_rsi: bool = True
    use_wto: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class NoroSilaConsensusFlip(Strategy):
    """Noro SILA v1.6L eight-indicator consensus trend flip.

    FMZ index 5421 (趋势跟踪短线交易策略Trend-Following-Short-term-Trading-Strategy.md).
    Executable Pine: aggregate WOW/BMA/BarColor/SuperTrend/DI/TTS/RSI/WTO votes; ``arr`` on
    ``posi`` regime change at sensitivity ±5; ``strategy.entry`` long/short on ``arr``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    2026-08-21: TTS limits use previous bar highest/lowest/avgTR like Pine ``[1]`` offsets.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NoroSilaConsensusFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._close_window: deque[float] = deque(maxlen=30)
        self._open_sma = _PineSma(30)
        self._close_sma = _PineSma(30)
        self._bar_colors: deque[int] = deque(maxlen=8)
        self._atr3 = _WilderRma(3)
        self._prev_close: float | None = None
        self._trend_up: float | None = None
        self._trend_down: float | None = None
        self._sup_trend = 0
        self._str = 0.0
        self._plus_dm = 0.0
        self._minus_dm = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._atr1 = _WilderRma(1)
        self._avg_tr_wma = _PineWma(21)
        self._high21: deque[float] = deque(maxlen=21)
        self._low21: deque[float] = deque(maxlen=21)
        self._prev_highest21: float | None = None
        self._prev_lowest21: float | None = None
        self._prev_avg_tr: float | None = None
        self._ret = 0.0
        self._tts_pos = 0
        self._rsi13 = _SourceRsi(13)
        self._wto_esa = _PineEma(10)
        self._wto_d = _PineEma(10)
        self._wto_tci = _PineEma(21)
        self._wow_trend = 0
        self._trend1 = 0
        self._trend2 = 0
        self._center_prev = 0.0
        self._bma_trend = 0
        self._bar_trend = 0
        self._di_trend = 0
        self._tts_trend = 0
        self._rsi_trend = 0
        self._wto_trend = 0
        self._posi = 0
        self._prev_posi = 0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        go_long, go_short = signals
        if not go_long and not go_short:
            return
        close = bar.close.as_double()
        if go_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif go_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        prev_close = self._prev_close

        self._close_window.append(close)
        if len(self._close_window) < 30:
            self._prev_close = close
            return None
        last_high = max(self._close_window)
        last_low = min(self._close_window)
        center = (last_high + last_low) / 2.0
        body = (open_ + close) / 2.0
        if body > center:
            trend1 = 1
        elif body < center:
            trend1 = -1
        else:
            trend1 = self._trend1
        if center > self._center_prev:
            trend2 = 1
        elif center < self._center_prev:
            trend2 = -1
        else:
            trend2 = self._trend2
        self._trend1, self._trend2 = trend1, trend2
        self._center_prev = center
        if self.config.use_wow:
            if trend1 == 1 and trend2 == 1:
                self._wow_trend = 1
            elif trend1 == -1 and trend2 == -1:
                self._wow_trend = -1

        open_sma = self._open_sma.update(open_)
        close_sma = self._close_sma.update(close)
        if self.config.use_bma and open_sma is not None and close_sma is not None:
            if close_sma > open_sma:
                self._bma_trend = 1
            elif close_sma < open_sma:
                self._bma_trend = -1

        color = 1 if close > open_ else 0
        self._bar_colors.append(color)
        if self.config.use_bar_color and len(self._bar_colors) == 8:
            score = sum(self._bar_colors)
            if score > 5:
                self._bar_trend = 1
            elif score < 3:
                self._bar_trend = -1

        tr = high - low
        if prev_close is not None:
            tr = max(tr, abs(high - prev_close), abs(low - prev_close))
        atr3 = self._atr3.update(tr)
        if self.config.use_supertrend and atr3 is not None and prev_close is not None:
            hl2 = (high + low) / 2.0
            up = hl2 - 7.0 * atr3
            down = hl2 + 7.0 * atr3
            if self._trend_up is not None and prev_close > self._trend_up:
                up = max(up, self._trend_up)
            if self._trend_down is not None and prev_close < self._trend_down:
                down = min(down, self._trend_down)
            prev_trend_up = self._trend_up
            prev_trend_down = self._trend_down
            self._trend_up = up
            self._trend_down = down
            if prev_trend_up is not None and prev_trend_down is not None:
                if close > prev_trend_down:
                    self._sup_trend = 1
                elif close < prev_trend_up:
                    self._sup_trend = -1

        if prev_close is not None and self._prev_high is not None and self._prev_low is not None:
            true_range = max(max(high - low, abs(high - prev_close)), abs(low - prev_close))
            up_move = (
                max(high - self._prev_high, 0.0)
                if high - self._prev_high > self._prev_low - low
                else 0.0
            )
            down_move = (
                max(self._prev_low - low, 0.0)
                if self._prev_low - low > high - self._prev_high
                else 0.0
            )
            self._str = self._str - self._str / 14.0 + true_range
            self._plus_dm = self._plus_dm - self._plus_dm / 14.0 + up_move
            self._minus_dm = self._minus_dm - self._minus_dm / 14.0 + down_move
            if self.config.use_di and self._str:
                di_plus = self._plus_dm / self._str * 100.0
                di_minus = self._minus_dm / self._str * 100.0
                self._di_trend = 1 if di_plus > di_minus else -1

        atr1 = self._atr1.update(tr)
        avg_tr = self._avg_tr_wma.update(atr1 if atr1 is not None else tr)
        self._high21.append(high)
        self._low21.append(low)
        if self.config.use_tts and avg_tr is not None and len(self._high21) == 21 and len(self._low21) == 21:
            if (
                self._prev_highest21 is not None
                and self._prev_lowest21 is not None
                and self._prev_avg_tr is not None
            ):
                hi_limit = self._prev_highest21 - self._prev_avg_tr * 3.0
                lo_limit = self._prev_lowest21 + self._prev_avg_tr * 3.0
                if close > hi_limit and close > lo_limit:
                    self._ret = hi_limit
                elif close < lo_limit and close < hi_limit:
                    self._ret = lo_limit
                if close > self._ret:
                    self._tts_pos = 1
                elif close < self._ret:
                    self._tts_pos = -1
                self._tts_trend = 1 if self._tts_pos == 1 else -1 if self._tts_pos == -1 else self._tts_trend
            self._prev_highest21 = max(self._high21)
            self._prev_lowest21 = min(self._low21)
            self._prev_avg_tr = avg_tr

        rsi_val = self._rsi13.update(close)
        if self.config.use_rsi and rsi_val is not None:
            rsi_main = (rsi_val - 50.0) * 1.5
            if rsi_main > -10.0:
                self._rsi_trend = 1
            elif rsi_main < 10.0:
                self._rsi_trend = -1
            else:
                self._rsi_trend = 1 if self._tts_pos == 1 else -1 if self._tts_pos == -1 else self._rsi_trend

        esa = self._wto_esa.update(hlc3)
        if esa is not None:
            d_val = self._wto_d.update(abs(hlc3 - esa))
            if d_val is not None and d_val != 0.0:
                ci = (hlc3 - esa) / (0.015 * d_val)
                tci = self._wto_tci.update(ci)
                if self.config.use_wto and tci is not None:
                    if tci > 0:
                        self._wto_trend = 1
                    elif tci < 0:
                        self._wto_trend = -1
                    else:
                        self._wto_trend = 0

        trends = 0
        if self.config.use_wow:
            trends += self._wow_trend
        if self.config.use_bma:
            trends += self._bma_trend
        if self.config.use_bar_color:
            trends += self._bar_trend
        if self.config.use_supertrend:
            trends += self._sup_trend
        if self.config.use_di:
            trends += self._di_trend
        if self.config.use_tts:
            trends += self._tts_trend
        if self.config.use_rsi:
            trends += self._rsi_trend
        if self.config.use_wto:
            trends += self._wto_trend

        prev_posi = self._posi
        if trends >= int(self.config.uptrend_sensitivity):
            self._posi = 1
        elif trends <= -int(self.config.downtrend_sensitivity):
            self._posi = -1
        arr = 0
        if self._posi == 1 and prev_posi < 1:
            arr = 1
        elif self._posi == -1 and prev_posi > -1:
            arr = -1
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if not trade:
            return None
        return arr == 1, arr == -1

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._close_window.clear()
        self._open_sma.reset()
        self._close_sma.reset()
        self._bar_colors.clear()
        self._atr3.reset()
        self._prev_close = None
        self._trend_up = None
        self._trend_down = None
        self._sup_trend = 0
        self._str = 0.0
        self._plus_dm = 0.0
        self._minus_dm = 0.0
        self._prev_high = None
        self._prev_low = None
        self._wto_trend = 0
        self._atr1.reset()
        self._avg_tr_wma.reset()
        self._high21.clear()
        self._low21.clear()
        self._prev_highest21 = None
        self._prev_lowest21 = None
        self._prev_avg_tr = None
        self._ret = 0.0
        self._tts_pos = 0
        self._rsi13.reset()
        self._wto_esa.reset()
        self._wto_d.reset()
        self._wto_tci.reset()
        self._wow_trend = 0
        self._trend1 = 0
        self._trend2 = 0
        self._center_prev = 0.0
        self._bma_trend = 0
        self._bar_trend = 0
        self._di_trend = 0
        self._tts_trend = 0
        self._rsi_trend = 0
        self._posi = 0
        self._prev_posi = 0
        self._exit_pending = False
        self._deferred_entry = None
