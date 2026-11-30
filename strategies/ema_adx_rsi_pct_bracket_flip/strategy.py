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

STRATEGY_SLUG = "ema-adx-rsi-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class _DmiAdx:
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
        plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class EmaAdxRsiPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    adx_length: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    take_profit_multiplier: PositiveFloat = 1.03
    stop_loss_multiplier: PositiveFloat = 0.97
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaAdxRsiPctBracketFlip(Strategy):
    """EMA cross with ADX filter, percent bracket, and RSI exits.

    FMZ index 4305 (Multi-Timeframe-Dynamic-Trend-Following-Strategy-with-EMA-and-ADX-Integration.md).
    Long on fast/slow EMA cross up with ADX above threshold and RSI above oversold; short
    mirrored. Bracket limit/stop set from entry close multipliers; RSI extremes close open
    legs. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine 4h HTF EMAs are computed
    but never wired into entry booleans — omitted here.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal (or an RSI exit followed by an entry on the same bar) closes
    reduce-only first and opens the new side, arming its percent bracket, only
    once the strategy is flat with no working orders. The existing percent
    stop/target fixed at entry is kept as the loss exit; a bracket hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaAdxRsiPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_multiplier < 1.0:
            raise ValueError("stop_loss_multiplier must be in (0, 1)")
        if not 1.0 < config.take_profit_multiplier < 2.0:
            raise ValueError("take_profit_multiplier must be in (1, 2)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._dmi = _DmiAdx(int(config.adx_length), int(config.adx_smooth))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._has_pending() and not self._exit_pending:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if not self._exit_pending and (is_long or is_short) and self._stop_price <= 0.0:
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._set_brackets(average, long=is_long)
        if not self._exit_pending and (is_long or is_short):
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._exit_pending = True

        state = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch(is_long, is_short)
            return
        if state is None:
            return

        rsi_val = state["rsi"]
        exit_long = is_long and rsi_val > float(self.config.rsi_overbought)
        exit_short = is_short and rsi_val < float(self.config.rsi_oversold)
        holding_long = is_long and not exit_long
        holding_short = is_short and not exit_short
        side: OrderSide | None = None
        if state["bullish"] and not holding_long:
            side = OrderSide.BUY
        elif state["bearish"] and not holding_short:
            side = OrderSide.SELL
        must_close = exit_long or exit_short or (is_long and side == OrderSide.SELL) or (
            is_short and side == OrderSide.BUY
        )
        if must_close:
            self._clear_brackets()
            if side is not None:
                self._reverse(side, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
        elif side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._dmi.update(high, low, close)
        self._rsi.update_raw(close)

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._dmi.initialized
            and self._rsi.initialized
        ):
            return None

        fast_val = float(self._ema_fast.value)
        slow_val = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._prev_fast = fast_val
        self._prev_slow = slow_val

        if not trade or prev_fast is None or prev_slow is None:
            return None

        adx_ok = self._dmi.adx > float(self.config.adx_threshold)
        bullish = (
            _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            and adx_ok
            and rsi_val > float(self.config.rsi_oversold)
        )
        bearish = (
            _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            and adx_ok
            and rsi_val < float(self.config.rsi_overbought)
        )
        return {"bullish": bullish, "bearish": bearish, "rsi": rsi_val}

    def _set_brackets(self, close: float, *, long: bool) -> None:
        tp = float(self.config.take_profit_multiplier)
        sl = float(self.config.stop_loss_multiplier)
        if long:
            self._take_profit_price = close * tp
            self._stop_price = close * sl
        else:
            self._take_profit_price = close * (2.0 - tp)
            self._stop_price = close * (2.0 - sl)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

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

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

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
        self._enter(*pending)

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
        self._set_brackets(price, long=side == OrderSide.BUY)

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
