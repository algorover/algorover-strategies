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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-v-shadow-ema-cross-long"


def _rolling_stdev(values: deque[float]) -> float:
    window = list(values)
    mean = sum(window) / len(window)
    variance = sum((value - mean) ** 2 for value in window) / len(window)
    return variance**0.5


class _VptShadowProjector:
    """Pine VPT shadow projection producing ``out`` prices."""

    def __init__(self, window_len: int = 28, smooth_len: int = 14) -> None:
        self.window_len = window_len
        self.smooth_len = smooth_len
        self._cum_vpt = 0.0
        self._v_series: deque[float] = deque(maxlen=max(window_len, smooth_len) + 1)
        self._residuals: deque[float] = deque(maxlen=window_len)
        self._hl_spreads: deque[float] = deque(maxlen=window_len)
        self.out = 0.0
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def update(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        volume = bar.volume.as_double()

        hilow = (high - low) * 100.0
        if hilow <= 0.0:
            spreadvol = 0.0
        else:
            openclose = (close - open_px) * 100.0
            vol = volume / hilow
            spreadvol = openclose * vol

        self._cum_vpt += spreadvol
        # Pine: v = spreadvol + cum(spreadvol)
        v = spreadvol + self._cum_vpt
        self._v_series.append(v)
        self._hl_spreads.append(high - low)

        if len(self._v_series) < self.smooth_len:
            return None

        smooth_window = list(self._v_series)[-self.smooth_len :]
        smooth = sum(smooth_window) / len(smooth_window)
        residual = v - smooth
        self._residuals.append(residual)
        if len(self._residuals) < self.window_len or len(self._hl_spreads) < self.window_len:
            return None

        v_spread = _rolling_stdev(self._residuals)
        price_spread = _rolling_stdev(self._hl_spreads)
        if v_spread <= 0.0:
            shadow = 0.0
        else:
            shadow = residual / v_spread * price_spread

        self.out = high + shadow if shadow > 0.0 else low + shadow
        self._ready = True
        return self.out

    def reset(self) -> None:
        self.__init__(self.window_len, self.smooth_len)


class _VptAnchoredSupertrend:
    """SuperTrend anchored on ``ema(out)`` per Pine index 5354."""

    def __init__(self, atr_period: int, multiplier: float) -> None:
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._multiplier = multiplier
        self._up_trend = 0.0
        self._down_trend = 0.0
        self._trend = 1
        self._prev_close: float | None = None
        self._initialized = False
        self.st_line = 0.0

    @property
    def ready(self) -> bool:
        return self._initialized and self._atr.initialized

    def update(self, bar: Bar, anchor: float) -> None:
        self._atr.handle_bar(bar)
        if not self._atr.initialized:
            return
        close = bar.close.as_double()
        atr_val = float(self._atr.value)
        up_lev = anchor - self._multiplier * atr_val
        dn_lev = anchor + self._multiplier * atr_val
        if not self._initialized:
            self._up_trend = up_lev
            self._down_trend = dn_lev
            self._trend = 1
            self._initialized = True
            self._prev_close = close
            self.st_line = self._up_trend
            return

        prev_close = self._prev_close if self._prev_close is not None else close
        prev_up_trend = self._up_trend
        prev_down_trend = self._down_trend
        if prev_close > prev_up_trend:
            self._up_trend = max(up_lev, prev_up_trend)
        else:
            self._up_trend = up_lev
        if prev_close < prev_down_trend:
            self._down_trend = min(dn_lev, prev_down_trend)
        else:
            self._down_trend = dn_lev

        # Pine compares close to prior-bar bands: down_trend[1] / up_trend[1]
        if close > prev_down_trend:
            self._trend = 1
        elif close < prev_up_trend:
            self._trend = -1

        self.st_line = self._up_trend if self._trend == 1 else self._down_trend
        self._prev_close = close

    def reset(self) -> None:
        self._atr.reset()
        self._up_trend = 0.0
        self._down_trend = 0.0
        self._trend = 1
        self._prev_close = None
        self._initialized = False
        self.st_line = 0.0


class SupertrendVShadowEmaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 7
    supertrend_period: PositiveInt = 10
    supertrend_multiplier: PositiveFloat = 1.0
    vpt_window_len: PositiveInt = 28
    vpt_smooth_len: PositiveInt = 14
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 12.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendVShadowEmaCrossLong(Strategy):
    """VPT shadow EMA filter plus anchored SuperTrend crossover long.

    FMZ index 5354 (超趋势V策略Super-Trend-V-Strategy.md). Pine default direction
    is long-only. Entry when close crosses above ``st_line`` while close exceeds
    open EMA; exit long on crossunder with close below open EMA. VWAP deviation
    plots are not wired to ``strategy.entry``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; daily chart uses Pine ``len=7``.
    Review 2026-08-21: VPT ``v`` uses ``spreadvol + cum(spreadvol)``; ST trend
    flips against prior-bar bands like Pine ``down_trend[1]`` / ``up_trend[1]``.

    Changelog 2026-09-26 (Strategy Refactor V3): opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the account-balance ``notional_fraction``). Exits latch reduce-only closes
    until actually flat with no pending orders; no entry on that path. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price; an unexpected short
    or a position without a strategy record is closed. ``on_stop`` cancels orders and
    closes reduce-only.
    """

    def __init__(self, config: SupertrendVShadowEmaCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._projector = _VptShadowProjector(
            int(config.vpt_window_len),
            int(config.vpt_smooth_len),
        )
        self._out_ema = ExponentialMovingAverage(
            int(config.ema_length),
            MovingAverageType.EXPONENTIAL,
        )
        self._open_ema = ExponentialMovingAverage(
            int(config.ema_length),
            MovingAverageType.EXPONENTIAL,
        )
        self._supertrend = _VptAnchoredSupertrend(
            int(config.supertrend_period),
            float(config.supertrend_multiplier),
        )
        self._prev_close: float | None = None
        self._prev_st_line: float | None = None
        self._exit_pending = False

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
        signal = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signal is None or self._has_pending():
            return
        buy, sell = signal
        close_px = bar.close.as_double()
        if buy and not is_long:
            self._enter(OrderSide.BUY, close_px)
        elif sell and is_long:
            self._latch_exit(True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        out = self._projector.update(bar)
        if out is None:
            return None
        self._out_ema.update_raw(out)
        self._open_ema.update_raw(bar.open.as_double())
        if not self._out_ema.initialized or not self._open_ema.initialized:
            return None

        anchor = float(self._out_ema.value)
        self._supertrend.update(bar, anchor)
        if not self._supertrend.ready:
            return None

        close = bar.close.as_double()
        open_ema = float(self._open_ema.value)
        st_line = self._supertrend.st_line
        prev_close = self._prev_close
        prev_st = self._prev_st_line

        buy = sell = False
        if prev_close is not None and prev_st is not None:
            buy = prev_close <= prev_st and close > st_line and close > open_ema
            sell = prev_close >= prev_st and close < st_line and close < open_ema

        self._prev_close = close
        self._prev_st_line = st_line

        if not trade:
            return None
        return buy, sell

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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._projector.reset()
        self._out_ema.reset()
        self._open_ema.reset()
        self._supertrend.reset()
        self._prev_close = None
        self._prev_st_line = None
