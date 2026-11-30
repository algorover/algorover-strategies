from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "price-breakthrough-bollinger-band-a-strategy"


class PriceBreakthroughBollingerBandAConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Executable inputs for the FMZ Bollinger and Stochastic RSI signals."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 7
    bb_length: PositiveInt = 21
    bb_multiplier: PositiveFloat = 1.5
    rsi_length: PositiveInt = 11
    stoch_length: PositiveInt = 7
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 4
    oversold: float = 20.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.8


class _PineSma:
    """Fixed-window SMA that becomes available after one complete window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> None:
        self._values.append(value)
        self.value = sum(self._values) / self.period if len(self._values) == self.period else None

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _PineEma:
    """EMA with the SMA seed used by Pine Script."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """Wilder RSI with SMA-seeded moving averages of price changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self._previous is None:
            self._previous = value
            return
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else None
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


class _StochasticRsi:
    """Return smoothed K and D values from the source Stochastic RSI pipeline."""

    def __init__(self, stoch_length: int, smooth_k: int, smooth_d: int) -> None:
        self.stoch_length = stoch_length
        self._rsi_values: deque[float] = deque(maxlen=stoch_length)
        self._k = _PineSma(smooth_k)
        self._d = _PineSma(smooth_d)
        self.k: float | None = None
        self.d: float | None = None

    def update(self, rsi: float | None) -> None:
        if rsi is None:
            return
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.stoch_length:
            return
        low = min(self._rsi_values)
        high = max(self._rsi_values)
        raw = 0.0 if high == low else 100.0 * (rsi - low) / (high - low)
        self._k.update(raw)
        self.k = self._k.value
        if self.k is not None:
            self._d.update(self.k)
            self.d = self._d.value

    def reset(self) -> None:
        self._rsi_values.clear()
        self._k.reset()
        self._d.reset()
        self.k = None
        self.d = None


class PriceBreakthroughBollingerBandA(Strategy):
    """Reverse between long and short positions on the original FMZ signals.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate replace the
    fixed 1-unit trade_size; percent stop from the actual average entry with an exit latch;
    reversals close reduce-only first and open only once flat.
    """

    def __init__(self, config: PriceBreakthroughBollingerBandAConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_multiplier)
        self.ema = _PineEma(config.ema_length)
        self.rsi = _PineRsi(config.rsi_length)
        self.stochastic_rsi = _StochasticRsi(config.stoch_length, config.smooth_k, config.smooth_d)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_ema: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        side = self._update_signal_state(bar.close.as_double())
        if self._risk_exit(bar):
            return
        if side is None or self._has_pending():
            return
        self._reverse_to(side, bar.close.as_double())

    def _update_signal_state(self, close: float) -> OrderSide | None:
        """Update all close-based indicators and return BUY, SELL, or None."""
        self.bollinger.update_raw(close, close, close)
        self.ema.update(close)
        self.rsi.update(close)
        self.stochastic_rsi.update(self.rsi.value)

        current_upper = self.bollinger.upper if self.bollinger.initialized else None
        current_lower = self.bollinger.lower if self.bollinger.initialized else None
        side = self._signal_side(
            previous_close=self._previous_close,
            current_close=close,
            previous_upper=self._previous_upper,
            current_upper=current_upper,
            previous_lower=self._previous_lower,
            current_lower=current_lower,
            previous_ema=self._previous_ema,
            current_ema=self.ema.value,
            k=self.stochastic_rsi.k,
            d=self.stochastic_rsi.d,
            oversold=self.config.oversold,
        )
        self._previous_close = close
        self._previous_upper = current_upper
        self._previous_lower = current_lower
        self._previous_ema = self.ema.value
        return side

    @staticmethod
    def _signal_side(
        *,
        previous_close: float | None,
        current_close: float,
        previous_upper: float | None,
        current_upper: float | None,
        previous_lower: float | None,
        current_lower: float | None,
        previous_ema: float | None,
        current_ema: float | None,
        k: float | None,
        d: float | None,
        oversold: float,
    ) -> OrderSide | None:
        """Apply Pine crossover semantics and preserve the FMZ signal priority."""
        if previous_close is None:
            return None
        crossed_upper = (
            previous_upper is not None
            and current_upper is not None
            and previous_close <= previous_upper
            and current_close > current_upper
        )
        if crossed_upper:
            return OrderSide.SELL
        crossed_lower = (
            previous_lower is not None
            and current_lower is not None
            and previous_close <= previous_lower
            and current_close > current_lower
        )
        long_ready = None not in (previous_ema, current_ema, k, d)
        if crossed_lower and long_ready:
            assert previous_ema is not None and current_ema is not None and k is not None and d is not None
            if k <= oversold and d <= oversold and current_ema > previous_ema:
                return OrderSide.BUY
        return None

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
        pct = float(self.config.stop_loss_pct)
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
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.bollinger.reset()
        self.ema.reset()
        self.rsi.reset()
        self.stochastic_rsi.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._previous_ema = None
