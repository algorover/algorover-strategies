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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hourly-ema-rsi-macd-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class HourlyEmaRsiMacdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    include_short: bool = True
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.03
    partial_exit_pct: PositiveInt = 50
    ema_fast: PositiveInt = 5
    ema_slow: PositiveInt = 13
    rsi_length: PositiveInt = 14
    macd_fast: PositiveInt = 8
    macd_slow: PositiveInt = 21
    macd_signal: PositiveInt = 5
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_sell_level: PositiveFloat = 60.0
    stoch_short_level: PositiveFloat = 80.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HourlyEmaRsiMacdBracket(Strategy):
    """Hourly EMA cross long with RSI filter, MACD/stoch exit, and percent brackets.

    FMZ index 3314 (Hourly-Fluctuation-Trading-Strategy.md). Executable Pine title
    targets 1-hour bars. Long entry: ``crossover(ema5, ema13) and rsi > 50`` when
    flat. Long exit: percent stop, sell when ``ema13 > ema5 and macd < signal and
    d > 60``, or partial at 2x take-profit. Optional short after long exit when
    ``d[6] > 80``. VIX ``request.security`` is plot-only and omitted. Chart TF is
    1h (``1-HOUR-LAST-EXTERNAL``).

    Strategy Refactor V3: the shared managed capital-fraction decision with the Runtime
    exposure snapshot replaces Pine 15% equity / account-balance sizing. The delayed
    short after a signal exit is deferred until ``on_position_closed`` proves the account
    flat with nothing pending. Bracket levels are recorded only for a submitted entry and
    rebuilt from ``avg_px_open`` after a restart; a net position without a strategy
    position record is closed. Stop exits latch (cancel open orders, keep closing
    reduce-only) until flat with nothing pending; a short armed by a long stop is then
    evaluated on a later bar. Partial exits use the actual position quantity, reduce-only.
    """

    def __init__(self, config: HourlyEmaRsiMacdBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("stop_loss_pct", "take_profit_pct"):
            if not 0.0001 <= getattr(config, name) < 1.0:
                raise ValueError(f"{name} must be a fraction of at least 0.0001 and below 1")
        if not 1 <= config.partial_exit_pct <= 100:
            raise ValueError("partial_exit_pct must be between 1 and 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(config.ema_fast)
        self._ema_slow = ExponentialMovingAverage(config.ema_slow)
        self._rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(config.macd_fast)
        self._macd_slow = ExponentialMovingAverage(config.macd_slow)
        self._macd_signal = ExponentialMovingAverage(config.macd_signal)
        stoch_len = int(config.stoch_length)
        self._stoch_src: deque[float] = deque(maxlen=stoch_len)
        self._k_hist: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._d_hist: deque[float] = deque(maxlen=7)
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._stop_price = 0.0
        self._two_x_tp = 0.0
        self._short_stop = 0.0
        self._short_two_x_tp = 0.0
        self._start_short = False
        self._long_partial_done = False
        self._short_partial_done = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snap = self._advance(bar)
        # A deferred short entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(close, is_long=is_long)
        if self._exit_pending or stop_hit:
            if stop_hit and is_long and self.config.include_short:
                self._start_short = True
            self._reset_long_state()
            self._reset_short_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if snap is None or self._has_pending():
            return

        prev_d, d_val, buy_sig, sell_sig = snap
        closing = False
        acted = False

        if is_long:
            if sell_sig:
                if self.config.include_short:
                    self._start_short = True
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_long_state()
                is_long = False
                closing = True
            elif not self._long_partial_done and close >= self._two_x_tp:
                self._partial_close(int(self.config.partial_exit_pct))
                sl_pct = float(self.config.take_profit_pct) * 0.5
                self._stop_price = close * (1.0 - sl_pct)
                self._long_partial_done = True

        if is_short:
            if not self._short_partial_done and close <= self._short_two_x_tp:
                self._partial_close(int(self.config.partial_exit_pct))
                tp_pct = float(self.config.take_profit_pct) * 0.5
                self._short_stop = close * (1.0 + tp_pct)
                self._short_partial_done = True

        if self._start_short and self.config.include_short and not is_short:
            d6 = self._d_hist[-7] if len(self._d_hist) >= 7 else None
            if d6 is not None and d6 > float(self.config.stoch_short_level):
                if closing:
                    # Close first; open the short only once actually flat.
                    self._deferred_entry = (OrderSide.SELL, close)
                else:
                    self._open(OrderSide.SELL, close)
                acted = True
            self._start_short = False

        if buy_sig and not is_long and not is_short and not closing and not acted:
            self._open(OrderSide.BUY, close)

    def _open(self, side: OrderSide, close: float) -> None:
        """Submit an opening order and record its bracket only when submitted."""
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._set_long_bracket(close)
        else:
            self._set_short_bracket(close)

    def _set_long_bracket(self, anchor: float) -> None:
        self._stop_price = anchor * (1.0 - float(self.config.stop_loss_pct))
        self._two_x_tp = anchor * (1.0 + 2.0 * float(self.config.take_profit_pct))
        self._long_partial_done = False

    def _set_short_bracket(self, anchor: float) -> None:
        self._short_stop = anchor * (1.0 + float(self.config.stop_loss_pct))
        self._short_two_x_tp = anchor * (1.0 - 2.0 * float(self.config.take_profit_pct))
        self._short_partial_done = False

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if is_long:
            if self._stop_price <= 0.0:
                # Restart without recorded bracket state: rebuild from the actual average entry.
                self._set_long_bracket(entry)
            return close < self._stop_price
        if self._short_stop <= 0.0:
            self._set_short_bracket(entry)
        return close > self._short_stop

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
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

    def _advance(
        self,
        bar: Bar,
    ) -> tuple[float | None, float | None, bool, bool] | None:
        close = bar.close.as_double()
        prev_ef = self._prev_ema_fast
        prev_es = self._prev_ema_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_line = self._macd_fast.value - self._macd_slow.value
        self._macd_signal.update_raw(macd_line)
        if (
            prev_ef is None
            or prev_es is None
            or not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or not self._rsi.initialized
            or not self._macd_signal.initialized
        ):
            self._prev_ema_fast = self._ema_fast.value
            self._prev_ema_slow = self._ema_slow.value
            return None

        self._stoch_src.append(close)
        d_val: float | None = None
        prev_d: float | None = self._d_hist[-1] if self._d_hist else None
        if len(self._stoch_src) == self._stoch_src.maxlen:
            window = list(self._stoch_src)
            hi = max(window)
            lo = min(window)
            k_val = 100.0 * (close - lo) / (hi - lo) if hi > lo else 50.0
            self._k_hist.append(k_val)
            if len(self._k_hist) == self._k_hist.maxlen:
                d_val = sum(self._k_hist) / len(self._k_hist)
                self._d_hist.append(d_val)

        if d_val is None:
            self._prev_ema_fast = self._ema_fast.value
            self._prev_ema_slow = self._ema_slow.value
            return None

        ef = self._ema_fast.value
        es = self._ema_slow.value
        rsi = self._rsi.value
        signal = self._macd_signal.value
        buy_sig = _crossed_over(prev_ef, prev_es, ef, es) and rsi > 50.0
        sell_sig = es > ef and macd_line < signal and d_val > float(self.config.stoch_sell_level)
        self._prev_ema_fast = ef
        self._prev_ema_slow = es
        return prev_d, d_val, buy_sig, sell_sig

    def _partial_close(self, pct: int) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        qty = pos.quantity.as_double()
        close_qty = qty * pct / 100.0
        if close_qty <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        try:
            quantity = self.instrument.make_qty(close_qty, round_down=True)
        except (ValueError, AttributeError):
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _reset_long_state(self) -> None:
        self._stop_price = self._two_x_tp = 0.0
        self._long_partial_done = False

    def _reset_short_state(self) -> None:
        self._short_stop = self._short_two_x_tp = 0.0
        self._short_partial_done = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_reset(self) -> None:
        self._prev_ema_fast = self._prev_ema_slow = None
        self._stoch_src.clear()
        self._k_hist.clear()
        self._d_hist.clear()
        self._reset_long_state()
        self._reset_short_state()
        self._start_short = False
        self._exit_pending = False
        self._deferred_entry = None
