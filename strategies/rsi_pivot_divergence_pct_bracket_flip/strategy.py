from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-pivot-divergence-pct-bracket-flip"


@dataclass(frozen=True)
class _RsiPivotSample:
    rsi: float
    low: float
    high: float


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev_src: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self._prev_src is None:
            self._prev_src = src
            return None
        change = src - self._prev_src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
        else:
            period = float(self.period)
            self._avg_gain = (self._avg_gain * (period - 1.0) + gain) / period
            self._avg_loss = (self._avg_loss * (period - 1.0) + loss) / period
        self._prev_src = src
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain else 0.0
        elif self._avg_gain == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._avg_gain / self._avg_loss))
        return self.value


class _RsiPivotDivergenceEngine:
    def __init__(self, pivot_left: int, pivot_right: int, range_min: int, range_max: int) -> None:
        self.pivot_left = pivot_left
        self.pivot_right = pivot_right
        self.range_min = range_min
        self.range_max = range_max
        self._bar_index = -1
        self._samples: deque[_RsiPivotSample] = deque(maxlen=pivot_left + pivot_right + 1)
        self._prev_low_pivot: tuple[int, _RsiPivotSample] | None = None
        self._prev_high_pivot: tuple[int, _RsiPivotSample] | None = None

    def update(self, rsi: float, low: float, high: float) -> tuple[bool, bool]:
        self._bar_index += 1
        self._samples.append(_RsiPivotSample(rsi=rsi, low=low, high=high))
        if len(self._samples) < self._samples.maxlen:
            return False, False
        samples = tuple(self._samples)
        candidate = samples[self.pivot_left]
        is_pivot_low = all(
            candidate.rsi <= sample.rsi for index, sample in enumerate(samples) if index != self.pivot_left
        )
        is_pivot_high = all(
            candidate.rsi >= sample.rsi for index, sample in enumerate(samples) if index != self.pivot_left
        )
        bull = self._bullish(candidate) if is_pivot_low else False
        bear = self._bearish(candidate) if is_pivot_high else False
        return bull, bear

    def _in_range(self, previous_index: int) -> bool:
        bars_since = self._bar_index - previous_index - 1
        return self.range_min <= bars_since <= self.range_max

    def _bullish(self, candidate: _RsiPivotSample) -> bool:
        previous = self._prev_low_pivot
        self._prev_low_pivot = (self._bar_index, candidate)
        if previous is None or not self._in_range(previous[0]):
            return False
        prior = previous[1]
        rsi_hl = candidate.rsi > prior.rsi
        price_ll = candidate.low < prior.low
        return price_ll and rsi_hl

    def _bearish(self, candidate: _RsiPivotSample) -> bool:
        previous = self._prev_high_pivot
        self._prev_high_pivot = (self._bar_index, candidate)
        if previous is None or not self._in_range(previous[0]):
            return False
        prior = previous[1]
        rsi_lh = candidate.rsi < prior.rsi
        price_hh = candidate.high > prior.high
        return price_hh and rsi_lh

    def reset(self) -> None:
        self._bar_index = -1
        self._samples.clear()
        self._prev_low_pivot = None
        self._prev_high_pivot = None


class RsiPivotDivergencePctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 60
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 5
    range_lower: PositiveInt = 5
    range_upper: PositiveInt = 60
    long_rsi_max: PositiveFloat = 40.0
    short_rsi_min: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 0.055
    take_profit_pct: PositiveFloat = 0.165
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiPivotDivergencePctBracketFlip(Strategy):
    """RSI pivot divergence entries with percent bracket exits.

    FMZ index 5714. Wilder RSI(60) on OHLC4 with pivot divergence (left/right 5,
    range 5-60). Long on bullish divergence when RSI<40; short on bearish when
    RSI>60. Pine XAU pip stops (11/33 pips * 0.1) converted to ~0.055%/0.165%
    brackets at reference gold ~2000. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending (the port closed and
    opened in the same bar). The source percent stop from the actual average fill, or a net
    position without a strategy position record, cancels orders and latches reduce-only
    closes until actually flat with nothing pending; no entry on that path. The take-profit
    stays a single reduce-only close.
    """

    def __init__(self, config: RsiPivotDivergencePctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._divergence = _RsiPivotDivergenceEngine(
            pivot_left=int(config.pivot_left),
            pivot_right=int(config.pivot_right),
            range_min=int(config.range_lower),
            range_max=int(config.range_upper),
        )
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return
        bull_div, bear_div, rsi_val = signals
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif in_position:
            avg = self._avg_px()
            if avg is not None and self._take_profit_hit(high, low, avg_px=avg, is_long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = is_short = False

        if self._has_pending():
            return

        if bull_div and rsi_val < float(self.config.long_rsi_max) and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif bear_div and rsi_val > float(self.config.short_rsi_min) and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        src = (o + h + l + c) / 4.0
        rsi_val = self._rsi.update(src)
        if rsi_val is None or not self._rsi.initialized:
            return None
        bull, bear = self._divergence.update(rsi_val, l, h)
        if not trade:
            return None
        return bull, bear, rsi_val

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent stop from the actual average fill, compared scaled by 100."""
        avg_px = self._avg_px()
        if avg_px is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg_px * (100.0 - pct)
        return high * 100.0 >= avg_px * (100.0 + pct)

    def _take_profit_hit(self, high: float, low: float, *, avg_px: float, is_long: bool) -> bool:
        pct = float(self.config.take_profit_pct)
        if is_long:
            return high * 100.0 >= avg_px * (100.0 + pct)
        return low * 100.0 <= avg_px * (100.0 - pct)

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._divergence.reset()
        self._exit_pending = False
        self._deferred_entry = None
