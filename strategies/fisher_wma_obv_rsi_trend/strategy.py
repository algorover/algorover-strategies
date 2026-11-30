from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)

STRATEGY_SLUG = "fisher-wma-obv-rsi-trend"


def fisher_step(
    hl2: float,
    window: tuple[float, ...],
    *,
    previous_value: float | None,
    previous_fisher: float | None,
) -> tuple[float | None, float | None]:
    if not window:
        raise ValueError("window must not be empty")
    highest = max(window)
    lowest = min(window)
    if highest == lowest:
        return None, None
    prior_value = previous_value if previous_value is not None else 0.0
    value = 0.33 * 2 * ((hl2 - lowest) / (highest - lowest) - 0.5) + 0.67 * prior_value
    clamped = 0.999 if value > 0.99 else -0.999 if value < -0.99 else value
    prior_fisher = previous_fisher if previous_fisher is not None else 0.0
    fisher = 0.5 * log((1.0 + clamped) / (1.0 - clamped)) + 0.5 * prior_fisher
    return value, fisher


def pine_wma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    total = 0.0
    weight_sum = 0.0
    for i, val in enumerate(window):
        weight = length - i
        total += val * weight
        weight_sum += weight
    return total / weight_sum


class _FisherTrack:
    def __init__(self, base_length: int, multiplier: int) -> None:
        self.window_size = base_length * multiplier
        self.hl2_values: deque[float] = deque(maxlen=self.window_size)
        self._raw: float | None = None
        self.fisher: float | None = None
        self.prev_fisher: float | None = None

    def update(self, hl2: float) -> None:
        self.prev_fisher = self.fisher
        self.hl2_values.append(hl2)
        if len(self.hl2_values) < self.window_size:
            return
        self._raw, self.fisher = fisher_step(
            hl2,
            tuple(self.hl2_values),
            previous_value=self._raw,
            previous_fisher=self.fisher,
        )

    @property
    def ready(self) -> bool:
        return self.fisher is not None and self.prev_fisher is not None

    def rising(self) -> bool:
        assert self.fisher is not None and self.prev_fisher is not None
        return self.fisher > self.prev_fisher

    def falling(self) -> bool:
        assert self.fisher is not None and self.prev_fisher is not None
        return self.fisher < self.prev_fisher

    def reset(self) -> None:
        self.hl2_values.clear()
        self._raw = None
        self.fisher = None
        self.prev_fisher = None


class FisherWmaObvRsiTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fisher_length: PositiveInt = 10
    fisher_mult1: PositiveInt = 1
    fisher_mult2: PositiveInt = 2
    fisher_mult3: PositiveInt = 4
    fisher_mult4: PositiveInt = 8
    rsi_length: PositiveInt = 14
    wma_length: PositiveInt = 10
    obv_length: PositiveInt = 20
    obv_bull_filter: float = 0.1
    obv_bear_filter: float = -0.1
    rsi_buy_filter: PositiveFloat = 1.66
    rsi_sell_filter: PositiveFloat = 1.0
    reversal_up_filter: float = 0.7
    reversal_down_filter: float = -0.7
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FisherWmaObvRsiTrend(Strategy):
    """Four-line Fisher transform with WMA, OBV, and scaled RSI trend flips.

    FMZ index 3298 (Multi-Indicator-Trend-Tracking-Strategy.md).
    Executable Pine: buy when all Fisher lines rise with scaled RSI, bullish WMA slope,
    and OBV oscillator above 0.1; sell symmetric with bearish filters. Reversal filters
    close open legs without reversing. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Pine start-date gate omitted. OBV uses bar volume. Managed ``order_fraction``
    replaces Pine percent-of-equity sizing.
    Changelog 2026-08-14: signed OBV/reversal filters typed as float (PositiveFloat
    rejected Pine ``obv_bear_filter=-0.1`` / ``reversal_down_filter=-0.7``).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (notional_fraction 0.3 →
    order_fraction 0.3 at leverage 1), close-then-open flip, stop_loss_pct and exit latch.
    """

    def __init__(self, config: FisherWmaObvRsiTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        base = int(config.fisher_length)
        self._fish1 = _FisherTrack(base, int(config.fisher_mult1))
        self._fish2 = _FisherTrack(base, int(config.fisher_mult2))
        self._fish4 = _FisherTrack(base, int(config.fisher_mult3))
        self._fish8 = _FisherTrack(base, int(config.fisher_mult4))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._close_hist: deque[float] = deque(maxlen=int(config.wma_length) + 2)
        self._prev_wma: float | None = None
        self._obv_cum = 0.0
        self._prev_close: float | None = None
        self._obv_hist: deque[float] = deque(maxlen=int(config.obv_length) + 4)
        self._obv_ema = ExponentialMovingAverage(int(config.obv_length))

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
        signals = self._advance(bar, trade=True)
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
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy, sell, rev_up, rev_down = signals
        close = bar.close.as_double()

        closing = False
        if (rev_down and is_long) or (rev_up and is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            closing = True

        if buy and not is_long:
            side = OrderSide.BUY
        elif sell and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average entry; rebuilt from the cache after restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hl2 = (high + low) / 2.0

        for track in (self._fish1, self._fish2, self._fish4, self._fish8):
            track.update(hl2)

        self._rsi.update_raw(close)
        self._close_hist.append(close)
        wma_val = pine_wma(self._close_hist, int(self.config.wma_length))

        if self._prev_close is not None:
            change = close - self._prev_close
            if change > 0.0:
                self._obv_cum += volume
            elif change < 0.0:
                self._obv_cum -= volume
        self._prev_close = close
        self._obv_hist.append(self._obv_cum * 0.01)
        self._obv_ema.update_raw(self._obv_cum * 0.01)

        if (
            not all(t.ready for t in (self._fish1, self._fish2, self._fish4, self._fish8))
            or not self._rsi.initialized
            or wma_val is None
            or self._prev_wma is None
            or not self._obv_ema.initialized
        ):
            if wma_val is not None:
                self._prev_wma = wma_val
            return None

        rsi_val = (float(self._rsi.value) - 50.0) / 10.0
        is_wma_bull = wma_val > self._prev_wma
        is_wma_bear = wma_val < self._prev_wma
        obv_osc = (self._obv_cum * 0.01) - float(self._obv_ema.value)

        all_rise = all(t.rising() for t in (self._fish1, self._fish2, self._fish4, self._fish8))
        all_fall = all(t.falling() for t in (self._fish1, self._fish2, self._fish4, self._fish8))

        buy = (
            all_rise
            and rsi_val > float(self.config.rsi_buy_filter)
            and is_wma_bull
            and obv_osc > float(self.config.obv_bull_filter)
        )
        sell = (
            all_fall
            and rsi_val < float(self.config.rsi_sell_filter)
            and is_wma_bear
            and obv_osc < float(self.config.obv_bear_filter)
        )
        rev_up = all_rise and rsi_val > float(self.config.reversal_up_filter)
        rev_down = all_fall and rsi_val < float(self.config.reversal_down_filter)

        self._prev_wma = wma_val
        if not trade:
            return (False, False, False, False)
        return buy, sell, rev_up, rev_down

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        for track in (self._fish1, self._fish2, self._fish4, self._fish8):
            track.reset()
        self._rsi.reset()
        self._close_hist.clear()
        self._prev_wma = None
        self._obv_cum = 0.0
        self._prev_close = None
        self._obv_hist.clear()
        self._obv_ema.reset()
        self._exit_pending = False
        self._deferred_entry = None
