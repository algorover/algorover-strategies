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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "keltner-ema200-rsi-breakout-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        alpha = 2.0 / (self._period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class KeltnerEma200RsiBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 2.0
    trend_ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    bracket_atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KeltnerEma200RsiBreakoutBracketFlip(Strategy):
    """Keltner upper/lower breakout with EMA200 trend filter and RSI confirmation.

    FMZ index 5719 (Advanced-Dynamic-Range-Breakout-Trend-Following-Strategy.md).
    Long on ``crossover(close, upper_band)`` with ``close > ema200`` and ``rsi > 50``;
    short on lower-band crossunder below EMA200 with ``rsi < 50``. Exit long when
    ``crossunder(close, kc_basis)``; short exit on basis crossover. Brackets at
    1.5×/2.0× ATR(14). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The ATR bracket distances are
    recorded at entry and anchored to the actual average entry price of the cached
    position every bar; after a restart without recorded distances they are rebuilt
    from the current bracket ATR, and a position without a strategy record (or
    without ATR) is closed. A bracket breach cancels open orders and closes
    reduce-only through a persistent latch until actually flat with nothing pending,
    with no entry on that path. A flip closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill ATR brackets,
    exit latch and close-then-open flip.
    """

    def __init__(self, config: KeltnerEma200RsiBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._kc_basis = _PineEma(int(config.kc_length))
        self._kc_atr = _WilderAtr(int(config.kc_length))
        self._bracket_atr = _WilderAtr(int(config.bracket_atr_length))
        self._trend_ema = _PineEma(int(config.trend_ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_basis: float | None = None
        self._stop_distance: float | None = None
        self._take_profit_distance: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self._exit_long = False
        self._exit_short = False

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
        long_entry, short_entry = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        closing = False
        if is_long and self._exit_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long, closing = False, True
        if is_short and self._exit_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short, closing = False, True

        close = bar.close.as_double()
        bracket_atr = self._bracket_atr.value
        if bracket_atr is None:
            return

        if long_entry and not is_long:
            self._stage(OrderSide.BUY, close, bracket_atr, opposite_open=is_short or closing)
        elif short_entry and not is_short:
            self._stage(OrderSide.SELL, close, bracket_atr, opposite_open=is_long or closing)

    def _stage(self, side: OrderSide, price: float, atr_val: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open position first; open only once actually flat.
            self._deferred_entry = (side, price, atr_val)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price, atr_val)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr_val)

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
        self._clear_brackets()
        return False

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """ATR bracket anchored to the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_distance is None or self._take_profit_distance is None:
            # Restart without recorded distances: rebuild them from the current bracket ATR.
            atr_val = self._bracket_atr.value
            if atr_val is None or atr_val <= 0.0:
                return True
            self._set_brackets(atr_val)
        if is_long:
            return low <= entry - self._stop_distance or high >= entry + self._take_profit_distance
        return high >= entry + self._stop_distance or low <= entry - self._take_profit_distance

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        basis = self._kc_basis.update(close)
        kc_atr = self._kc_atr.update(high, low, close)
        self._bracket_atr.update(high, low, close)
        trend = self._trend_ema.update(close)
        self._rsi.update(close)

        if (
            basis is None
            or kc_atr is None
            or trend is None
            or not self._rsi.initialized
            or self._prev_close is None
            or self._prev_upper is None
            or self._prev_lower is None
        ):
            self._store_prev(close, basis, kc_atr)
            return False, False

        upper = basis + float(self.config.kc_mult) * kc_atr
        lower = basis - float(self.config.kc_mult) * kc_atr
        rsi = self._rsi.value
        long_entry = (
            _crossed_over(self._prev_close, self._prev_upper, close, upper)
            and close > trend
            and rsi > 50.0
        )
        short_entry = (
            _crossed_under(self._prev_close, self._prev_lower, close, lower)
            and close < trend
            and rsi < 50.0
        )
        self._exit_long = (
            self._prev_basis is not None
            and _crossed_under(self._prev_close, self._prev_basis, close, basis)
        )
        self._exit_short = (
            self._prev_basis is not None
            and _crossed_over(self._prev_close, self._prev_basis, close, basis)
        )
        self._store_prev(close, basis, kc_atr)
        if not trade:
            return False, False
        return long_entry, short_entry

    def _store_prev(
        self,
        close: float,
        basis: float | None,
        kc_atr: float | None,
    ) -> None:
        self._prev_close = close
        if basis is not None and kc_atr is not None:
            self._prev_basis = basis
            self._prev_upper = basis + float(self.config.kc_mult) * kc_atr
            self._prev_lower = basis - float(self.config.kc_mult) * kc_atr

    def _set_brackets(self, atr_val: float) -> None:
        self._stop_distance = float(self.config.stop_atr_mult) * atr_val
        self._take_profit_distance = float(self.config.take_profit_atr_mult) * atr_val

    def _clear_brackets(self) -> None:
        self._stop_distance = None
        self._take_profit_distance = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr_val: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._set_brackets(atr_val)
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

    def on_reset(self) -> None:
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_basis = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
