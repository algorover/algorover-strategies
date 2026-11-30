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
from nautilus_trader.indicators import (
    AverageTrueRange,
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-15m-sr-momentum-atr-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Mtf15mSrMomentumAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    sr_length: PositiveInt = 15
    rsi_period: PositiveInt = 14
    rsi_short_max: PositiveFloat = 35.0
    rsi_long_min: PositiveFloat = 65.0
    atr_period: PositiveInt = 14
    atr_break_mult: PositiveFloat = 0.2
    atr_tp_mult: PositiveFloat = 2.0
    atr_sl_mult: PositiveFloat = 0.2
    swing_length: PositiveInt = 5
    ema_fast_period: PositiveInt = 9
    ema_slow_period: PositiveInt = 50
    volume_avg_period: PositiveInt = 20
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Mtf15mSrMomentumAtrBracket(Strategy):
    """15m support/resistance breakout with RSI, EMA and ATR brackets.

    FMZ index 4070 (Multi-Timeframe-Support-Resistance-Momentum-Scalping-Strategy-with-Volatility-Adjusted-Risk-Management.md).
    Executable Pine uses 15-minute ``ta.lowest/ta.highest(15)`` as S/R and trades breakouts
    on the chart timeframe with RSI/EMA/volume filters and ATR stop/take-profit at entry.
    Source backtest ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; S/R from
    ``15-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A reversal closes the open side reduce-only
    first and opens only in ``on_position_closed`` once flat with nothing pending. The
    swing/ATR stop and ATR take profit fixed at entry are kept; bracket exits latch until
    flat with nothing pending. A position without recorded bracket state (e.g. after a
    restart) or without a strategy position record is closed through the same latch
    because the ATR stop has no preset distance to rebuild from. The Nautilus RSI value
    is on a 0-1 scale while the thresholds are 0-100; the port keeps that comparison.
    """

    def __init__(self, config: Mtf15mSrMomentumAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_sl_mult < 0.01:
            raise ValueError("atr_sl_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.htf_bar_spec}",
        )
        sr = int(config.sr_length)
        self._htf_lows: deque[float] = deque(maxlen=sr)
        self._htf_highs: deque[float] = deque(maxlen=sr)
        self._htf_low: float | None = None
        self._htf_high: float | None = None
        self._prev_close: float | None = None
        self._prev_htf_low: float | None = None
        self._prev_htf_high: float | None = None
        swing = int(config.swing_length)
        self._highs: deque[float] = deque(maxlen=swing)
        self._lows: deque[float] = deque(maxlen=swing)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._avg_atr = SimpleMovingAverage(int(config.atr_period))
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._volume_avg = SimpleMovingAverage(int(config.volume_avg_period))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if exit_hit:
            self._clear_brackets()
            is_long = False
            is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        atr = self._atr.value if self._atr.initialized else 0.0
        if long_sig and not is_long:
            swing_low = min(self._lows) if self._lows else low
            self._stop_price = swing_low - float(self.config.atr_sl_mult) * atr
            self._take_profit_price = close + float(self.config.atr_tp_mult) * atr
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            swing_high = max(self._highs) if self._highs else high
            self._stop_price = swing_high + float(self.config.atr_sl_mult) * atr
            self._take_profit_price = close - float(self.config.atr_tp_mult) * atr
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance_htf(self, bar: Bar) -> None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._htf_lows.append(low)
        self._htf_highs.append(high)
        if len(self._htf_lows) >= int(self.config.sr_length):
            self._htf_low = min(self._htf_lows)
            self._htf_high = max(self._htf_highs)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        if self._atr.initialized:
            self._avg_atr.update_raw(float(self._atr.value))
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._volume_avg.update_raw(volume)

        long_sig = short_sig = False
        if (
            trade
            and self._htf_low is not None
            and self._htf_high is not None
            and self._prev_close is not None
            and self._prev_htf_low is not None
            and self._prev_htf_high is not None
            and self._rsi.initialized
            and self._atr.initialized
            and self._avg_atr.initialized
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._volume_avg.initialized
        ):
            atr = float(self._atr.value)
            breakdown = (
                _crossed_under(self._prev_close, self._prev_htf_low, close, self._htf_low)
                and close < self._htf_low
            )
            breakout = (
                _crossed_over(self._prev_close, self._prev_htf_high, close, self._htf_high)
                and close > self._htf_high
            )
            strong_down = (
                float(self._rsi.value) < float(self.config.rsi_short_max)
                and close < self._htf_low - atr * float(self.config.atr_break_mult)
                and atr > float(self._avg_atr.value)
            )
            strong_up = (
                float(self._rsi.value) > float(self.config.rsi_long_min)
                and close > self._htf_high + atr * float(self.config.atr_break_mult)
                and atr > float(self._avg_atr.value)
            )
            ema_fast = float(self._ema_fast.value)
            ema_slow = float(self._ema_slow.value)
            high_volume = volume > float(self._volume_avg.value)
            short_sig = (
                breakdown
                and strong_down
                and close < ema_fast
                and close < ema_slow
                and high_volume
            )
            long_sig = (
                breakout
                and strong_up
                and close > ema_fast
                and close > ema_slow
                and high_volume
            )

        self._prev_close = close
        self._prev_htf_low = self._htf_low
        self._prev_htf_high = self._htf_high
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # No recorded entry bracket (e.g. restart): close instead of holding unprotected.
            return True
        if long:
            return (
                self._stop_price > 0.0
                and low <= self._stop_price
                or self._take_profit_price > 0.0
                and high >= self._take_profit_price
            )
        return (
            self._stop_price > 0.0
            and high >= self._stop_price
            or self._take_profit_price > 0.0
            and low <= self._take_profit_price
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._htf_lows.clear()
        self._htf_highs.clear()
        self._htf_low = None
        self._htf_high = None
        self._prev_close = None
        self._prev_htf_low = None
        self._prev_htf_high = None
        self._highs.clear()
        self._lows.clear()
        self._rsi.reset()
        self._atr.reset()
        self._avg_atr.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._volume_avg.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
