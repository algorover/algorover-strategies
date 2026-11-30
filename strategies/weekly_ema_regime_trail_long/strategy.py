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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "weekly-ema-regime-trail-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class WeeklyEmaRegimeTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    ema_length: PositiveInt = 20
    atr_length: PositiveInt = 5
    atr_regime_mult: PositiveFloat = 0.25
    rsi_length: PositiveInt = 7
    use_rsi_filter: bool = False
    rsi_momentum_threshold: PositiveFloat = 70.0
    trail_low_length: PositiveInt = 7
    caution_range_atr_mult: PositiveFloat = 1.5
    caution_trail_atr_mult: PositiveFloat = 0.2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 180


class WeeklyEmaRegimeTrailLong(Strategy):
    """Weekly EMA regime filter with ATR trail stop — long only.

    FMZ index 3306 (Multi-Timeframe-Bitcoin-Trading-Strategy-Based-on-EMA-and-RSI-
    Dynamic-Momentum-Strength.md). Executable Pine: daily chart with
    ``request.security(..., \"W\", ema)`` regime filter, optional RSI(7)>70 gate
    (default off), caution bar-range filter blocking entries, ratcheting stop from
    ``ta.highest(low,7)-ATR``. Exit when close below trail or weekly EMA.
    Native ``1-DAY`` + ``1-WEEK`` bars replace ``request.security``. Long only.
    2026-08-14: Pine entry-before-exit order; no same-bar re-entry after stop-out.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    ratcheting ATR trail (and the weekly-EMA close exit) is the loss exit: a hit cancels
    orders and latches reduce-only closes until flat with nothing pending, with no entry on
    that path. The trail holds no entry-price state, so after a restart it is recomputed
    from the recent lows exactly as on the first bar of a new position.
    """

    def __init__(self, config: WeeklyEmaRegimeTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._daily_ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._lows: deque[float] = deque(maxlen=int(config.trail_low_length))
        self._highs: deque[float] = deque(maxlen=int(config.trail_low_length))
        self._htf_ema = 0.0
        self._prev_close: float | None = None
        self._prev_bullish = False
        self._prev_caution = False
        self._trail_stop: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._snapshot_htf_ema()
        elif data.bar_type == self.signal_bar_type:
            self._warmup_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._snapshot_htf_ema()
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._warmup_daily(bar)
        was_long = self.portfolio.is_net_long(self.config.instrument_id)
        latching = self._exit_pending and self._latch_exit(was_long)

        if (
            self._htf_ema <= 0.0
            or not self._daily_ema.initialized
            or not self._atr.initialized
            or not self._rsi.initialized
            or self._prev_close is None
        ):
            self._prev_close = close
            return

        atr_val = float(self._atr.value)
        market_price = self._prev_close
        regime = market_price > (self._htf_ema + atr_val * float(self.config.atr_regime_mult))
        rsi_val = float(self._rsi.value)
        bullish = regime and (
            rsi_val > float(self.config.rsi_momentum_threshold) or not self.config.use_rsi_filter
        )
        caution = bullish and (
            (max(self._highs, default=high) - low) > atr_val * float(self.config.caution_range_atr_mult)
        )

        if (
            not latching
            and not was_long
            and bullish
            and not caution
            and not self._has_pending()
        ):
            self._trail_stop = None
            self._enter(OrderSide.BUY, close)

        if was_long and not latching:
            atr_mult = (
                float(self.config.caution_trail_atr_mult)
                if self._prev_caution
                else 1.0
            )
            temp_stop = max(self._lows, default=low) - atr_val * atr_mult
            if self._trail_stop is None or temp_stop > self._trail_stop:
                self._trail_stop = temp_stop
            if self._trail_stop is not None and (
                close < self._trail_stop or close < self._htf_ema
            ):
                self._trail_stop = None
                self._latch_exit(True)

        self._prev_close = close
        self._prev_bullish = bullish
        self._prev_caution = caution

    def _snapshot_htf_ema(self) -> None:
        if self._daily_ema.initialized:
            self._htf_ema = float(self._daily_ema.value)

    def _warmup_daily(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._daily_ema.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        self._rsi.update_raw(close)
        self._lows.append(bar.low.as_double())
        self._highs.append(bar.high.as_double())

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._daily_ema.reset()
        self._atr.reset()
        self._rsi.reset()
        self._lows.clear()
        self._highs.clear()
        self._htf_ema = 0.0
        self._prev_close = None
        self._prev_bullish = False
        self._prev_caution = False
        self._trail_stop = None
        self._exit_pending = False
