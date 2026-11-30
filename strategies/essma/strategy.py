from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _RollingWindow:
    """Maintain a fixed-size source window for Pine-compatible averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> None:
        self.values.append(value)

    @property
    def ready(self) -> bool:
        return len(self.values) == self.period

    def reset(self) -> None:
        self.values.clear()


class _MovingAverages:
    """Calculate the five moving-average terms used by the source ESSMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._window = _RollingWindow(period)
        self._ema: float | None = None
        self._rma: float | None = None
        self._smma_history: deque[float | None] = deque(maxlen=2)

    def update(self, value: float) -> tuple[float, float, float, float, float] | None:
        """Return SMMA, EMA, SMA, WMA, and RMA after the shared warm-up."""
        self._window.update(value)
        if self._ema is None:
            self._ema = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self._ema = alpha * value + (1.0 - alpha) * self._ema
        if not self._window.ready:
            self._smma_history.append(None)
            return None

        values = self._window.values
        sma = sum(values) / self.period
        denominator = self.period * (self.period + 1) / 2
        wma = sum(
            item * weight for weight, item in enumerate(values, start=1)
        ) / denominator

        if self._rma is None:
            self._rma = sma
        else:
            self._rma = (self._rma * (self.period - 1) + value) / self.period

        # The source explicitly reads smma[2], producing two interleaved recursions.
        two_bars_ago = self._smma_history[0] if len(self._smma_history) == 2 else None
        if two_bars_ago is None:
            smma = sma
        else:
            smma = (two_bars_ago * (self.period - 1) + value) / self.period
        self._smma_history.append(smma)
        return smma, self._ema, sma, wma, self._rma

    def reset(self) -> None:
        self._window.reset()
        self._ema = None
        self._rma = None
        self._smma_history.clear()


class _WeightedMovingAverage:
    """Calculate a linearly weighted average with the newest value heaviest."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._window = _RollingWindow(period)

    def update(self, value: float) -> float | None:
        self._window.update(value)
        if not self._window.ready:
            return None
        denominator = self.period * (self.period + 1) / 2
        return sum(
            item * weight
            for weight, item in enumerate(self._window.values, start=1)
        ) / denominator

    def reset(self) -> None:
        self._window.reset()


class _AverageTrueRange:
    """Calculate Pine ta.atr using true range followed by Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._true_ranges = _RollingWindow(period)
        self._value: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self._true_ranges.update(true_range)
        if not self._true_ranges.ready:
            return None
        if self._value is None:
            self._value = sum(self._true_ranges.values) / self.period
        else:
            self._value = (
                self._value * (self.period - 1) + true_range
            ) / self.period
        return self._value

    def reset(self) -> None:
        self._true_ranges.reset()
        self._value = None
        self._previous_close = None


class EssmaSignal:
    """Maintain ESSMA curves and emit directions only on confirmed crosses."""

    def __init__(
        self,
        length: int,
        sma_weight: float,
        ema_weight: float,
        wma_weight: float,
        smma_weight: float,
        rma_weight: float,
        use_atr: bool,
        atr_length: int,
    ) -> None:
        self._sma_weight = sma_weight
        self._ema_weight = ema_weight
        self._wma_weight = wma_weight
        self._smma_weight = smma_weight
        self._rma_weight = rma_weight
        self._has_zero_weight = any(
            weight == 0.0
            for weight in (
                sma_weight,
                ema_weight,
                wma_weight,
                smma_weight,
                rma_weight,
            )
        )
        self._use_atr = use_atr
        self._atr = _AverageTrueRange(atr_length)
        self._smma = _MovingAverages(length)
        self._ema = _MovingAverages(length)
        self._sma = _MovingAverages(length)
        self._wma = _MovingAverages(length)
        self._rma = _MovingAverages(length)
        self._smooth = _WeightedMovingAverage(length)
        self.essma: float | None = None
        self.smooth: float | None = None

    def update(
        self,
        source: float,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> str | None:
        """Update one closed bar and return LONG, SHORT, or no signal."""
        atr = self._atr.update(high, low, close)
        if self._use_atr:
            if atr is None:
                return None
            selected_source = atr
        else:
            selected_source = source

        smma_values = self._smma.update(selected_source * self._smma_weight)
        ema_values = self._ema.update(selected_source * self._ema_weight)
        sma_values = self._sma.update(selected_source * self._sma_weight)
        wma_values = self._wma.update(selected_source * self._wma_weight)
        rma_values = self._rma.update(selected_source * self._rma_weight)
        if None in (smma_values, ema_values, sma_values, wma_values, rma_values):
            return None
        if self._has_zero_weight:
            return None

        assert smma_values is not None
        assert ema_values is not None
        assert sma_values is not None
        assert wma_values is not None
        assert rma_values is not None
        next_essma = (
            smma_values[0] / self._smma_weight
            + ema_values[1] / self._ema_weight
            + sma_values[2] / self._sma_weight
            - wma_values[3] / self._wma_weight
            - rma_values[4] / self._rma_weight
            + open_price
            + close
        ) / 3.0
        next_smooth = self._smooth.update(next_essma)
        if next_smooth is None:
            return None

        previous_essma, previous_smooth = self.essma, self.smooth
        self.essma, self.smooth = next_essma, next_smooth
        if previous_essma is None or previous_smooth is None:
            return None
        if next_essma > next_smooth and previous_essma <= previous_smooth:
            return "LONG"
        if next_essma < next_smooth and previous_essma >= previous_smooth:
            return "SHORT"
        return None

    def reset(self) -> None:
        self._atr.reset()
        self._smma.reset()
        self._ema.reset()
        self._sma.reset()
        self._wma.reset()
        self._rma.reset()
        self._smooth.reset()
        self.essma = None
        self.smooth = None


STRATEGY_SLUG = "essma"


class EssmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ ESSMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 50
    sma_weight: float = 2.0
    ema_weight: float = 2.0
    wma_weight: float = 2.0
    smma_weight: float = 2.0
    rma_weight: float = 2.0
    use_atr: bool = False
    atr_length: PositiveInt = 14
    price_source: str = "close"
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00011


class Essma(Strategy):
    """Trade FMZ strategy 362637 ESSMA crosses on closed hourly bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1 SOL order maps to ``order_fraction``).
    An opposite cross closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders, instead of
    the source single netting reversal order. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EssmaConfig) -> None:
        super().__init__(config)
        if config.price_source not in {
            "close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"
        }:
            raise ValueError("Unsupported price source")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal = EssmaSignal(
            length=config.length,
            sma_weight=config.sma_weight,
            ema_weight=config.ema_weight,
            wma_weight=config.wma_weight,
            smma_weight=config.smma_weight,
            rma_weight=config.rma_weight,
            use_atr=config.use_atr,
            atr_length=config.atr_length,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if direction is None or self._has_pending():
            return
        if direction == "LONG" and not is_long:
            side = OrderSide.BUY
        elif direction == "SHORT" and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _update_signal(self, bar: Bar) -> str | None:
        return self.signal.update(
            source=self._source_price(bar),
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _source_price(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        sources = {
            "close": close,
            "high": high,
            "low": low,
            "open": open_price,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + 2.0 * close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return sources[self.config.price_source]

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
