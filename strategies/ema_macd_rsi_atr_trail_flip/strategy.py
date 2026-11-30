from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-macd-rsi-atr-trail-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class EmaMacdRsiAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    macd_fast_length: PositiveInt = 6
    macd_slow_length: PositiveInt = 13
    macd_signal_length: PositiveInt = 6
    rsi_length: PositiveInt = 9
    rsi_long_low: PositiveFloat = 40.0
    rsi_long_high: PositiveFloat = 75.0
    rsi_short_high: PositiveFloat = 60.0
    take_profit_pct: PositiveFloat = 1.0
    atr_length: PositiveInt = 14
    atr_trail_mult: PositiveFloat = 0.8
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class EmaMacdRsiAtrTrailFlip(Strategy):
    """Fast MACD cross with EMA trend and RSI filter; percent TP plus ATR trailing stop.

    FMZ index 3931 (Multi-Indicator-Synergistic-Short-Term-Trend-Following-Strategy.md).
    Long when close above EMA(20), MACD(6,13,6) bullish cross, RSI in 40–75; short when below
    EMA, MACD bearish cross, RSI below 60.     Take-profit at 1% from entry; trailing stop activates
    after price moves 0.8×ATR and trails 0.8×ATR from the extreme. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    2026-08-18 review: advance indicators before exit checks; compute MACD crosses on every bar
    (not only when ``trade=True``).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    The trailing stop only arms after a favourable move, so a ``stop_loss_pct``
    stop from the actual average fill is checked on completed bars. Any exit
    cancels orders and latches reduce-only closes until actually flat. After a
    restart the take-profit/trail reference is rebuilt from the average fill.
    """

    def __init__(self, config: EmaMacdRsiAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_trail_mult < 0.01:
            raise ValueError("atr_trail_mult must be >= 0.01")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._entry_price = 0.0
        self._trail_stop = 0.0
        self._trail_active = False
        self._extreme_price = 0.0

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
        signals = self._advance(bar, trade=False)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(long=is_long, high=high, low=low)
        if self._exit_pending or loss_stop:
            self._clear_trade_state()
            self._run_exit_latch(is_long, is_short)
            return
        if (is_long or is_short) and self._entry_price <= 0.0:
            # Restart without recorded entry state: rebuild from the actual average fill.
            self._set_trade_state(self._average_fill())
        if signals is None:
            return
        atr_val = self._atr.value

        if (is_long or is_short) and self._entry_price > 0.0:
            tp_frac = float(self.config.take_profit_pct) / 100.0
            exit_hit = False
            if is_long:
                take = self._entry_price * (1.0 + tp_frac)
                if high >= take:
                    exit_hit = True
                elif atr_val is not None:
                    trail_dist = float(self.config.atr_trail_mult) * atr_val
                    if not self._trail_active and high >= self._entry_price + trail_dist:
                        self._trail_active = True
                        self._extreme_price = high
                        self._trail_stop = high - trail_dist
                    if self._trail_active:
                        self._extreme_price = max(self._extreme_price, high)
                        self._trail_stop = max(self._trail_stop, self._extreme_price - trail_dist)
                        exit_hit = low <= self._trail_stop
            else:
                take = self._entry_price * (1.0 - tp_frac)
                if low <= take:
                    exit_hit = True
                elif atr_val is not None:
                    trail_dist = float(self.config.atr_trail_mult) * atr_val
                    if not self._trail_active and low <= self._entry_price - trail_dist:
                        self._trail_active = True
                        self._extreme_price = low
                        self._trail_stop = low + trail_dist
                    if self._trail_active:
                        self._extreme_price = min(self._extreme_price, low)
                        self._trail_stop = min(self._trail_stop, self._extreme_price + trail_dist)
                        exit_hit = high >= self._trail_stop
            if exit_hit:
                self._clear_trade_state()
                self._run_exit_latch(is_long, is_short)
                return

        if self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, is_long)

    def _stage(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
            self._reverse(side, price)
        else:
            self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_trade_state(price)

    def _set_trade_state(self, entry: float) -> None:
        self._entry_price = entry
        self._trail_stop = 0.0
        self._trail_active = False
        self._extreme_price = entry

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)
        if not (
            self._ema.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        ema_val = float(self._ema.value)
        rsi_val = float(self._rsi.value) * 100.0

        long_sig = short_sig = False
        if self._prev_macd is not None and self._prev_signal is not None:
            macd_buy = _crossed_over(self._prev_macd, self._prev_signal, macd_line, signal_line)
            macd_sell = _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line)
            rsi_ok = rsi_val > float(self.config.rsi_long_low) and rsi_val < float(self.config.rsi_long_high)
            long_sig = close > ema_val and macd_buy and rsi_ok
            short_sig = close < ema_val and macd_sell and rsi_val < float(self.config.rsi_short_high)

        self._prev_macd = macd_line
        self._prev_signal = signal_line
        return long_sig, short_sig

    def _clear_trade_state(self) -> None:
        self._entry_price = 0.0
        self._trail_stop = 0.0
        self._trail_active = False
        self._extreme_price = 0.0

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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
        self._ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._prev_macd = None
        self._prev_signal = None
        self._clear_trade_state()
        self._pending_reversal = None
        self._exit_pending = False
