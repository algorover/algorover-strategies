from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self._length - 1) * self.value + src) / self._length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


def _sma(values: deque[float]) -> float:
    return sum(values) / len(values)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "pete-wave-sma-filter-trail-flip"


class PeteWaveSmaFilterTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 22
    atr_length: PositiveInt = 14
    atr_filter: PositiveFloat = 0.5
    trailing_stop_pct: PositiveFloat = 1.5
    pullback_threshold: PositiveFloat = 0.5
    min_candle_body: PositiveFloat = 0.5
    use_breakout_confirmation: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PeteWaveSmaFilterTrailFlip(Strategy):
    """SMA cross with ATR, pullback, body, and breakout filters plus percent stop.

    FMZ index 4945 (Pete-Wave-Trading-System-Strategy.md). Pine: ``crossover`` fast/slow
    SMA with ``atr > atrFilter``, pullback/body filters, optional highest/lowest breakout
    confirmation, and ``strategy.exit`` stop at ``position_avg_price * (1 ± trailingStop%)``
    refreshed each bar. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``ta.change`` is
    absolute close delta (Pine literal). 2026-08-20: price/fast crossover used prior close
    before bar update (was overwritten early).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the source
    trailing_stop_pct stop from the actual average entry now latches until flat; reduce-only reversals.
    """

    def __init__(self, config: PeteWaveSmaFilterTrailFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if not 0.1 <= config.trailing_stop_pct < 100.0:
            raise ValueError("trailing_stop_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        fl = int(config.fast_length)
        self._closes: deque[float] = deque(maxlen=fl + 4)
        self._highs: deque[float] = deque(maxlen=fl + 4)
        self._lows: deque[float] = deque(maxlen=fl + 4)
        self._atr = _WilderRma(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_price_fast_cross = False
        self._prev_price_fast_cross_under = False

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

        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        # Source stop (trailing_stop_pct from the actual average entry) with an exit latch.
        stopped = self._risk_exit(bar)
        long_sig, short_sig = self._advance(bar, trade=True)
        if stopped or self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        # Close any opposite position reduce-only first; the new side opens only once flat.
        if long_sig:
            self._reverse_to(OrderSide.BUY, close)
        elif short_sig:
            self._reverse_to(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        fl = int(self.config.fast_length)
        sl = int(self.config.slow_length)
        if len(self._closes) < sl:
            self._prev_close = close
            return False, False

        fast = _sma(deque(list(self._closes)[-fl:], maxlen=fl))
        slow = _sma(deque(list(self._closes)[-sl:], maxlen=sl))
        prev_close_bar = self._prev_close
        change = 0.0 if prev_close_bar is None else close - prev_close_bar

        if prev_close_bar is not None:
            tr = max(high - low, abs(high - prev_close_bar), abs(low - prev_close_bar))
            self._atr.update(tr)
        self._prev_close = close

        if self._prev_fast is None or self._prev_slow is None:
            self._prev_fast, self._prev_slow = fast, slow
            return False, False

        atr_ready = self._atr._ready
        atr_value = self._atr.value
        long_entry = (
            crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            and atr_ready
            and atr_value > float(self.config.atr_filter)
        )
        short_entry = (
            crossed_under(self._prev_fast, self._prev_slow, fast, slow)
            and atr_ready
            and atr_value > float(self.config.atr_filter)
        )

        price_cross_fast = (
            prev_close_bar is not None
            and crossed_over(prev_close_bar, self._prev_fast, close, fast)
        )
        price_cross_under_fast = (
            prev_close_bar is not None
            and crossed_under(prev_close_bar, self._prev_fast, close, fast)
        )
        pullback_long = price_cross_fast and change <= -float(self.config.pullback_threshold)
        pullback_short = price_cross_under_fast and change >= float(self.config.pullback_threshold)
        long_entry = long_entry and (pullback_long or not price_cross_fast)
        short_entry = short_entry and (pullback_short or not price_cross_under_fast)

        valid_long = (
            long_entry
            and change > 0.0
            and change >= float(self.config.min_candle_body)
        )
        valid_short = (
            short_entry
            and change < 0.0
            and change <= -float(self.config.min_candle_body)
        )

        if self.config.use_breakout_confirmation and len(self._highs) >= fl + 1:
            prior_high = max(list(self._highs)[-(fl + 1) : -1])
            prior_low = min(list(self._lows)[-(fl + 1) : -1])
            breakout_long = close > prior_high
            breakout_short = close < prior_low
        else:
            breakout_long = breakout_short = True

        self._prev_fast, self._prev_slow = fast, slow
        if not trade:
            return False, False
        return valid_long and breakout_long, valid_short and breakout_short

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.trailing_stop_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
