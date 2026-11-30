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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-engulf-macd-bracket-flip"
TREND_DIRECTIONS = ("Both", "Long Only", "Short Only")


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.avg_gain = 0.0
        self.avg_loss = 0.0
        self.value = 50.0
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self.initialized = False

    def update(self, close: float) -> float:
        if self.previous is None:
            self.previous = close
            return self.value
        change = close - self.previous
        self.previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return self.value
            self.avg_gain = sum(self._seed_gains) / self.period
            self.avg_loss = sum(self._seed_losses) / self.period
            self.initialized = True
        else:
            self.avg_gain = ((self.period - 1) * self.avg_gain + gain) / self.period
            self.avg_loss = ((self.period - 1) * self.avg_loss + loss) / self.period
        if self.avg_loss == 0.0:
            self.value = 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self.avg_gain / self.avg_loss)
        return self.value


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _majority_body(open_: float, close: float, high: float, low: float) -> bool:
    body = abs(close - open_)
    full = high - low
    if full <= 0.0:
        return False
    return body / full > 0.6


class EmaEngulfMacdBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 9
    risk_reward_ratio: PositiveFloat = 2.0
    min_stop_pct: PositiveFloat = 0.003
    use_macd_filter: bool = True
    trend_direction: str = "Both"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaEngulfMacdBracketFlip(Strategy):
    """EMA trend engulfing entries with optional 5m MACD filter brackets.

    FMZ index 5427 (Trend-Following-Variable-Position-Grid-Strategy.md).
    Long when close above EMA200, RSI above 50, bullish engulfing with majority
    body, and optional MACD line above signal on ``request.security(..., 5, ...)``.
    Stop/limit from engulfing body with minimum 0.3% stop distance. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; MACD feed ``5-MINUTE``.

    Changelog 2026-08-21: initial port.

    Managed runtime contract (V3): one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. An opposite
    signal closes the open side reduce-only first and opens the new side (with its
    bracket) only once flat with no working orders. A stop/limit bracket hit cancels
    orders and latches reduce-only closes of the actual position until flat with no
    pending orders; no entry is taken on that bar. After a restart with a position and
    no bracket state, the bracket is rebuilt from the actual average fill using the
    minimum stop distance ``min_stop_pct`` and ``risk_reward_ratio``.
    """

    def __init__(self, config: EmaEngulfMacdBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.min_stop_pct < 1.0:
            raise ValueError("min_stop_pct must be in [0.0001, 1)")
        if config.trend_direction not in TREND_DIRECTIONS:
            raise ValueError(f"trend_direction must be one of {TREND_DIRECTIONS}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.macd_bar_type = _derive_bar_type(config.instrument_id, config.macd_bar_spec)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd_fast = _PineEma(12)
        self._macd_slow = _PineEma(26)
        self._macd_signal = _PineEma(9)
        self._macd_line = 0.0
        self._macd_signal_line = 0.0
        self._macd_ready = False
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.macd_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.macd_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.macd_bar_type:
            self._advance_macd(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.macd_bar_type:
            self._advance_macd(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and not self._exit_pending and self._stop_price <= 0.0:
            self._restore_bracket(is_long=is_long)
        if self._exit_pending or (
            (is_long or is_short) and self._bracket_hit(high=high, low=low, is_long=is_long)
        ):
            newly_hit = not self._exit_pending
            signals = self._advance(bar, trade=True)
            self._clear_brackets()
            # No entry on the bar that hit the bracket; resume once actually flat.
            if self._latch_exit() or newly_hit:
                return
            is_long = is_short = False
        else:
            signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, long_bracket, short_bracket = signals
        close = bar.close.as_double()
        direction = self.config.trend_direction

        if long_sig and direction in {"Both", "Long Only"} and not is_long:
            stop, take = long_bracket
            if is_short:
                self._reverse(OrderSide.BUY, close, stop, take)
            else:
                self._enter(OrderSide.BUY, close, stop, take)
        elif short_sig and direction in {"Both", "Short Only"} and not is_short:
            stop, take = short_bracket
            if is_long:
                self._reverse(OrderSide.SELL, close, stop, take)
            else:
                self._enter(OrderSide.SELL, close, stop, take)

    def _advance_macd(self, bar: Bar) -> None:
        close = bar.close.as_double()
        fast = self._macd_fast.update(close)
        slow = self._macd_slow.update(close)
        self._macd_line = fast - slow
        self._macd_signal_line = self._macd_signal.update(self._macd_line)
        self._macd_ready = self._macd_fast.initialized and self._macd_slow.initialized

    def _advance(self, bar: Bar, *, trade: bool):
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        rsi = self._rsi.update(close)

        prev_open = self._prev_open
        prev_close = self._prev_close
        self._prev_open = open_
        self._prev_close = close

        if (
            not trade
            or prev_open is None
            or prev_close is None
            or not self._ema.initialized
            or not self._rsi.initialized
        ):
            return None

        macd_ok_long = not self.config.use_macd_filter or (
            self._macd_ready and self._macd_line > self._macd_signal_line
        )
        macd_ok_short = not self.config.use_macd_filter or (
            self._macd_ready and self._macd_line < self._macd_signal_line
        )

        bullish_engulf = (
            close > open_
            and prev_close < prev_open
            and (close - open_) > (prev_open - prev_close)
            and _majority_body(open_, close, high, low)
        )
        bearish_engulf = (
            close < open_
            and prev_close > prev_open
            and (open_ - close) > (prev_close - prev_open)
            and _majority_body(open_, close, high, low)
        )

        long_sig = close > self._ema.value and rsi > 50.0 and bullish_engulf and macd_ok_long
        short_sig = close < self._ema.value and rsi < 50.0 and bearish_engulf and macd_ok_short

        long_bracket = self._long_bracket(close, open_, close)
        short_bracket = self._short_bracket(close, open_, close)
        return long_sig, short_sig, long_bracket, short_bracket

    def _long_bracket(self, entry: float, open_: float, close: float) -> tuple[float, float]:
        body = abs(close - open_)
        minimum = entry * (1.0 - float(self.config.min_stop_pct))
        calculated = entry - body * 2.0
        stop = calculated if calculated < minimum else minimum
        risk = entry - stop
        take = entry + risk * float(self.config.risk_reward_ratio)
        return stop, take

    def _short_bracket(self, entry: float, open_: float, close: float) -> tuple[float, float]:
        body = abs(open_ - close)
        minimum = entry * (1.0 + float(self.config.min_stop_pct))
        calculated = entry + body * 2.0
        stop = calculated if calculated > minimum else minimum
        risk = stop - entry
        take = entry - risk * float(self.config.risk_reward_ratio)
        return stop, take

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _restore_bracket(self, *, is_long: bool) -> None:
        """Rebuild a lost bracket from the actual average fill and the minimum stop distance."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return
        distance = average * float(self.config.min_stop_pct)
        reward = distance * float(self.config.risk_reward_ratio)
        if is_long:
            self._stop_price = average - distance
            self._take_profit_price = average + reward
        else:
            self._stop_price = average + distance
            self._take_profit_price = average - reward

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse(self, side: OrderSide, price: float, stop: float, take: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price, stop, take)
        self._clear_brackets()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ) or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float, stop: float, take: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._take_profit_price = take
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.macd_bar_type)

    def on_reset(self) -> None:
        self._prev_open = None
        self._prev_close = None
        self._macd_ready = False
        self._clear_brackets()
        self._exit_pending = False
        self._pending_reversal = None
