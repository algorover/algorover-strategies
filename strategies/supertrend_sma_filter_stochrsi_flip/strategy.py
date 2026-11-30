from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "supertrend-sma-filter-stochrsi-flip"


def _rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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

    def reset(self) -> None:
        self._up = self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class SupertrendSmaFilterStochrsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 2
    atr_multiplier: PositiveFloat = 1.5
    filter_length: PositiveInt = 1
    stoch_rsi_length: PositiveInt = 2
    stoch_k_smooth: PositiveInt = 1
    stoch_rsi_overbought: PositiveFloat = 80.0
    stoch_rsi_oversold: PositiveFloat = 20.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendSmaFilterStochrsiFlip(Strategy):
    """SMA-band SuperTrend with SMA filter and Stochastic RSI cross flips.

    FMZ index 4677 (改进趋势跟踪动量突破趋势策略Improved-SuperTrend-Strategy.md). Uses
    Pine's non-classic SuperTrend: ``sma(close, n) ± mult * rma(rma(tr, n), n)``,
    then ``sma(super_trend, filter_length)``; long on ``crossover(close, filtered)``
    in uptrend with ``stoch_rsi < 80``; short symmetric with ``stoch_rsi > 20``;
    close on filtered-line cross while trend persists. Source ``period: 10m`` (unsupported
    on Binance) → ``1-HOUR-LAST-EXTERNAL`` with lengths rescaled 10/60.

    Changelog 2026-08-19: when close is inside both bands, downtrend branch overwrites
    super_trend like Pine (was ``elif`` that skipped upper band).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). An opposite
    entry closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar's
    high/low breaches the percentage from the actual average entry price (rebuilt from the
    cache after a restart), then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SupertrendSmaFilterStochrsiFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        n = int(config.atr_length)
        self._close_sma = SimpleMovingAverage(n)
        self._filter_sma = SimpleMovingAverage(int(config.filter_length))
        self._rsi = _WilderRsi(int(config.stoch_rsi_length))
        stoch_len = int(config.stoch_rsi_length)
        smooth = int(config.stoch_k_smooth)
        self._rsi_window: deque[float] = deque(maxlen=stoch_len)
        self._stoch_k_window: deque[float] = deque(maxlen=smooth)
        self._prev_close: float | None = None
        self._tr_rma: float | None = None
        self._atr_rma: float | None = None
        self._super_trend: float | None = None
        self._prev_close_px: float | None = None
        self._prev_filtered: float | None = None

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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return
        close = bar.close.as_double()
        if (state["exit_long"] and is_long) or (state["exit_short"] and is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if state["long_entry"] and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif state["short_entry"] and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)

    def _raw_stoch_rsi(self) -> float | None:
        if len(self._rsi_window) < self._rsi_window.maxlen:
            return None
        window = list(self._rsi_window)
        lo = min(window)
        hi = max(window)
        if hi <= lo:
            return 0.0
        return 100.0 * (window[-1] - lo) / (hi - lo)

    def _stoch_rsi(self) -> float | None:
        if len(self._stoch_k_window) < self._stoch_k_window.maxlen:
            return None
        return sum(self._stoch_k_window) / len(self._stoch_k_window)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        n = int(self.config.atr_length)
        self._tr_rma = _rma_next(self._tr_rma, tr, n)
        if self._tr_rma is None:
            self._prev_close = close
            return None
        self._atr_rma = _rma_next(self._atr_rma, self._tr_rma, n)
        self._close_sma.update_raw(close)
        if self._atr_rma is None or not self._close_sma.initialized:
            self._prev_close = close
            return None

        basis = float(self._close_sma.value)
        atr_val = self._atr_rma
        upper = basis + float(self.config.atr_multiplier) * atr_val
        lower = basis - float(self.config.atr_multiplier) * atr_val
        is_uptrend = close > lower
        is_downtrend = close < upper
        if is_uptrend:
            self._super_trend = lower
        if is_downtrend:
            self._super_trend = upper

        if self._super_trend is None:
            self._prev_close = close
            return None

        self._filter_sma.update_raw(self._super_trend)
        self._rsi.update(close)
        if self._rsi.initialized:
            self._rsi_window.append(self._rsi.value)
            raw_stoch = self._raw_stoch_rsi()
            if raw_stoch is not None:
                self._stoch_k_window.append(raw_stoch)

        if not self._filter_sma.initialized:
            self._prev_close = close
            return None

        filtered = float(self._filter_sma.value)
        stoch_rsi = self._stoch_rsi()
        prev_close_px = self._prev_close_px
        prev_filtered = self._prev_filtered
        self._prev_close_px = close
        self._prev_filtered = filtered
        self._prev_close = close

        if not trade or stoch_rsi is None or prev_close_px is None or prev_filtered is None:
            return None

        long_entry = (
            _crossed_over(prev_close_px, prev_filtered, close, filtered)
            and is_uptrend
            and stoch_rsi < float(self.config.stoch_rsi_overbought)
        )
        short_entry = (
            _crossed_under(prev_close_px, prev_filtered, close, filtered)
            and is_downtrend
            and stoch_rsi > float(self.config.stoch_rsi_oversold)
        )
        exit_long = _crossed_under(prev_close_px, prev_filtered, close, filtered) and is_uptrend
        exit_short = _crossed_over(prev_close_px, prev_filtered, close, filtered) and is_downtrend
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._position_avg()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._close_sma.reset()
        self._filter_sma.reset()
        self._rsi.reset()
        self._rsi_window.clear()
        self._stoch_k_window.clear()
        self._prev_close = None
        self._tr_rma = None
        self._atr_rma = None
        self._super_trend = None
        self._prev_close_px = None
        self._prev_filtered = None
