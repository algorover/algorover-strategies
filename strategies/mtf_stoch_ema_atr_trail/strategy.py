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
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-stoch-ema-atr-trail"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfStochEmaAtrTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    period_k: PositiveInt = 14
    period_d: PositiveInt = 3
    slowing: PositiveInt = 3
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    ema_length: PositiveInt = 38
    atr_length: PositiveInt = 11
    atr_mult: PositiveFloat = 1.5
    reward_mult: PositiveFloat = 2.0
    use_trailing_stop: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfStochEmaAtrTrail(Strategy):
    """Daily stochastic extremes filtered by EMA trend with ATR bracket and trail.

    FMZ index 4018 — Multi-Timeframe-Stochastic-Oscillator-Trend-Following-Trading-Strategy.md.
    Executable Pine: ``request.security(..., \"D\", stoch)`` smoothed on chart, long when K crosses
    above oversold with ``close > ema(50)``, short on crossunder overbought with ``close < ema``;
    stop ``1.5*ATR``, target ``2*stop``, optional ``1.5*ATR`` trail. Source ``period: 3h`` →
    ``4-HOUR-LAST-EXTERNAL`` (Binance no 3-HOUR). ``notional_fraction`` replaces Pine risk sizing.
    2026-08-18 review: ``ema_length`` / ``atr_length`` rescaled ``3h`` → ``4h``; daily raw ``ta.stoch``
    %K (``slowing=1``) then chart ``ta.sma(..., smooth_k)`` — no double smooth on HTF K.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending; brackets are
    set only for a submitted entry. The entry-fixed ATR stop, target and trail latch
    until flat with nothing pending. After a restart without bracket state the entry ATR
    is unknown, so the position is closed; a net position without a strategy position
    record is also closed.
    """

    def __init__(self, config: MtfStochEmaAtrTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._htf_stoch = Stochastics(
            int(config.period_k),
            int(config.period_d),
            1,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._k_smooth: deque[float] = deque(maxlen=int(config.slowing))
        self._prev_k: float | None = None
        self._k = 0.0
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_offset = 0.0
        self._trail_extreme: float | None = None
        self._trail_active = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)

        long_signal, short_signal = self._advance_signal(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or not self._ema.initialized or not self._atr.initialized:
            return
        if self._prev_k is None:
            return

        ema_val = float(self._ema.value)
        if (
            long_signal
            and self.config.allow_long
            and close > ema_val
            and not is_long
        ):
            if is_short:
                self._clear_brackets()
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif (
            short_signal
            and self.config.allow_short
            and close < ema_val
            and not is_short
        ):
            if is_long:
                self._clear_brackets()
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # Restart without bracket state: the entry ATR is unknown, so close.
            return True
        return self._manage_exit(long=is_long, high=high, low=low)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(entry=close, long=side == OrderSide.BUY)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _advance_htf(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._htf_stoch.update_raw(high, low, close)
        if self._htf_stoch.initialized:
            self._k_smooth.append(float(self._htf_stoch.value_k))

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema.update_raw(close)
        self._atr.update_raw(high, low, close)

        long_signal = short_signal = False
        if len(self._k_smooth) >= int(self.config.slowing):
            prev = self._prev_k
            self._k = sum(self._k_smooth) / len(self._k_smooth)
            if trade and prev is not None:
                oversold = float(self.config.oversold)
                overbought = float(self.config.overbought)
                long_signal = prev <= oversold < self._k
                short_signal = prev >= overbought > self._k
            self._prev_k = self._k
        return long_signal, short_signal

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        stop_dist = float(self._atr.value) * float(self.config.atr_mult)
        tp_dist = stop_dist * float(self.config.reward_mult)
        self._trail_offset = float(self._atr.value) * float(self.config.atr_mult)
        self._trail_extreme = None
        self._trail_active = False
        if long:
            self._stop_price = entry - stop_dist
            self._take_profit_price = entry + tp_dist
        else:
            self._stop_price = entry + stop_dist
            self._take_profit_price = entry - tp_dist

    def _manage_exit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            if self._take_profit_price > 0.0 and high >= self._take_profit_price:
                return True
            if self.config.use_trailing_stop and self._trail_offset > 0.0:
                if not self._trail_active and high >= self._take_profit_price - self._trail_offset:
                    self._trail_active = True
                    self._trail_extreme = high
                if self._trail_active:
                    self._trail_extreme = max(self._trail_extreme or high, high)
                    trail_stop = (self._trail_extreme or high) - self._trail_offset
                    if low <= trail_stop:
                        return True
            if self._stop_price > 0.0 and low <= self._stop_price:
                return True
        else:
            if self._take_profit_price > 0.0 and low <= self._take_profit_price:
                return True
            if self.config.use_trailing_stop and self._trail_offset > 0.0:
                if not self._trail_active and low <= self._take_profit_price + self._trail_offset:
                    self._trail_active = True
                    self._trail_extreme = low
                if self._trail_active:
                    self._trail_extreme = min(self._trail_extreme or low, low)
                    trail_stop = (self._trail_extreme or low) + self._trail_offset
                    if high >= trail_stop:
                        return True
            if self._stop_price > 0.0 and high >= self._stop_price:
                return True
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_offset = 0.0
        self._trail_extreme = None
        self._trail_active = False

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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._htf_stoch.reset()
        self._k_smooth.clear()
        self._prev_k = None
        self._k = 0.0
        self._ema.reset()
        self._atr.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
