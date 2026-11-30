from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-engulfing-volume-breakout-long"


def _body_ratio(open_: float, close: float, high: float, low: float) -> float:
    span = abs(high - low)
    if span == 0.0:
        return 0.0
    return abs(open_ - close) / span * 100.0


def _bullish_engulfing(
    prev_open: float,
    prev_close: float,
    prev_low: float,
    prev_high: float,
    open_: float,
    close: float,
    low: float,
    high: float,
) -> bool:
    return (
        prev_open > prev_close
        and open_ <= close
        and low < prev_low
        and high > prev_high
    )


def _bearish_engulfing(
    prev_open: float,
    prev_close: float,
    prev_low: float,
    prev_high: float,
    open_: float,
    close: float,
    low: float,
    high: float,
) -> bool:
    return (
        prev_open < prev_close
        and open_ >= close
        and low < prev_low
        and high > prev_high
    )


class EmaEngulfingVolumeBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema: PositiveInt = 15
    long_ema: PositiveInt = 30
    body_ratio_min: PositiveFloat = 1.0
    volume_mult: PositiveFloat = 1.2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaEngulfingVolumeBreakoutLong(Strategy):
    """Dual-EMA uptrend with bullish engulfing, body ratio and volume surge long.

    FMZ index 4626 (指数均线封闭突破策略Dual-EMA-Engulfing-Breakout-Strategy.md).
    Long when close > short EMA > long EMA, bullish engulfing, both body ratios above
    threshold, and volume > prior volume * 1.2. Close on downtrend or bearish engulfing.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Long only (Pine has no short entry).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Migration-added loss exit (not in the source):
    ``stop_loss_pct`` below the actual average fill price (``avg_px_open``), checked on
    each completed bar low, so a restarted position is protected without recorded state.
    A stop hit, or a net long without a strategy position record, cancels open orders and
    latches reduce-only closing until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch.
    """

    def __init__(self, config: EmaEngulfingVolumeBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.short_ema >= config.long_ema:
            raise ValueError("short_ema must be less than long_ema")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.short_ema))
        self._ema_long = ExponentialMovingAverage(int(config.long_ema))
        self._prev_open = 0.0
        self._prev_close = 0.0
        self._prev_low = 0.0
        self._prev_high = 0.0
        self._prev_volume = 0.0
        self._have_prev = False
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
            self._remember_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if not self._have_prev:
            self._remember_bar(bar)
            return

        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        prev_open = self._prev_open
        prev_close = self._prev_close
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_volume = self._prev_volume

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        ready = self._ema_short.initialized and self._ema_long.initialized
        self._remember_bar(bar)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
        elif is_long and self._stop_hit(low):
            self._latch_exit(True)
            return

        if not ready or self._has_pending():
            return

        ema_short = float(self._ema_short.value)
        ema_long = float(self._ema_long.value)
        uptrend = close > ema_short and ema_short > ema_long
        downtrend = close < ema_short and ema_short < ema_long
        pre_ratio = _body_ratio(prev_open, prev_close, prev_high, prev_low)
        now_ratio = _body_ratio(open_, close, high, low)
        body_ok = (
            pre_ratio > float(self.config.body_ratio_min)
            and now_ratio > float(self.config.body_ratio_min)
        )
        volume_ok = volume > prev_volume * float(self.config.volume_mult)
        bull = _bullish_engulfing(
            prev_open, prev_close, prev_low, prev_high, open_, close, low, high,
        )
        bear = _bearish_engulfing(
            prev_open, prev_close, prev_low, prev_high, open_, close, low, high,
        )

        long_signal = uptrend and bull and body_ok and volume_ok
        close_signal = downtrend or bear
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and close_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if long_signal and not is_long:
            self._enter(close)

    def _stop_hit(self, low: float) -> bool:
        """Percent stop from the actual average fill; unrecorded net positions exit."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _remember_bar(self, bar: Bar) -> None:
        self._prev_open = bar.open.as_double()
        self._prev_close = bar.close.as_double()
        self._prev_low = bar.low.as_double()
        self._prev_high = bar.high.as_double()
        self._prev_volume = bar.volume.as_double()
        self._have_prev = True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_short.reset()
        self._ema_long.reset()
        self._have_prev = False
        self._exit_pending = False
