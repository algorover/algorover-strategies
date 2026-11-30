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


STRATEGY_SLUG = "stoch-atr-dynamic-threshold"


class WilderAverage:
    """Calculate the Pine RMA seed and recursive Wilder updates."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("Wilder average length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
            self.seed.clear()
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class AtrRsi:
    """Return RSI of ATR with Pine-compatible Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.atr_average = WilderAverage(length)
        self.gain_average = WilderAverage(length)
        self.loss_average = WilderAverage(length)
        self.previous_close: float | None = None
        self.previous_atr: float | None = None

    def update(self, *, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        atr = self.atr_average.update(true_range)
        if atr is None:
            return None
        if self.previous_atr is None:
            self.previous_atr = atr
            return None
        change = atr - self.previous_atr
        self.previous_atr = atr
        average_gain = self.gain_average.update(max(change, 0.0))
        average_loss = self.loss_average.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


def crossed_over(
    previous_value: float,
    value: float,
    previous_threshold: float,
    threshold: float,
) -> bool:
    """Return whether a series crossed above a dynamic threshold."""
    return value > threshold and previous_value <= previous_threshold


def crossed_under(
    previous_value: float,
    value: float,
    previous_threshold: float,
    threshold: float,
) -> bool:
    """Return whether a series crossed below a dynamic threshold."""
    return value < threshold and previous_value >= previous_threshold


class StochAtrSignal:
    """Convert completed OHLC bars into the FMZ long-short reversal signal."""

    def __init__(self, *, length: int, smooth_k: int, low_line: float) -> None:
        if length < 1 or smooth_k < 1:
            raise ValueError("Signal lengths must be positive")
        if not -50.0 <= low_line <= 50.0:
            raise ValueError("low_line must be between -50 and 50")
        self.length = length
        self.smooth_k = smooth_k
        self.low_line = low_line
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.raw_stoch: deque[float] = deque(maxlen=smooth_k)
        self.atr_rsi = AtrRsi(length)
        self.previous_k: float | None = None
        self.previous_low: float | None = None
        self.previous_up: float | None = None

    def update(self, *, high: float, low: float, close: float) -> str | None:
        """Return LONG, SHORT, or None after updating all source indicators."""
        self.highs.append(high)
        self.lows.append(low)
        atr_rsi = self.atr_rsi.update(high=high, low=low, close=close)
        if len(self.highs) < self.length:
            return None
        lowest = min(self.lows)
        highest = max(self.highs)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self.raw_stoch.append(raw)
        if len(self.raw_stoch) < self.smooth_k or atr_rsi is None:
            return None

        k = sum(self.raw_stoch) / self.smooth_k
        low_threshold = atr_rsi + self.low_line
        up_threshold = 100.0 - atr_rsi - self.low_line
        side: str | None = None
        if (
            self.previous_k is not None
            and self.previous_low is not None
            and self.previous_up is not None
        ):
            short_entry = crossed_under(
                self.previous_k,
                k,
                self.previous_low,
                low_threshold,
            )
            long_entry = crossed_over(
                self.previous_k,
                k,
                self.previous_up,
                up_threshold,
            )
            close_short = crossed_over(
                self.previous_k,
                k,
                self.previous_low,
                low_threshold,
            )
            close_long = crossed_under(
                self.previous_k,
                k,
                self.previous_up,
                up_threshold,
            )
            skip = (close_short or close_long) and (short_entry or long_entry)
            if not skip and long_entry:
                side = "LONG"
            elif not skip and short_entry:
                side = "SHORT"
        self.previous_k = k
        self.previous_low = low_threshold
        self.previous_up = up_threshold
        return side


class StochAtrDynamicThresholdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 428794 Stochastic and ATR-RSI execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    length: PositiveInt = 34
    smooth_k: PositiveInt = 2
    low_line: float = 10.0
    warmup_days: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class StochAtrDynamicThreshold(Strategy):
    """Reverse the net position on the source Stochastic threshold crossings.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    ``quantity`` of 1 contract maps to ``order_fraction`` 0.00061133 of the 100000
    initial capital at leverage 1 (1 x the 61.133 USDT median HYPEUSDT daily close from
    2026-05-22 to 2026-08-20). The source single 2x netting reversal order is replaced by
    a reduce-only close followed by a new entry in ``on_position_closed`` once the account
    is flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: StochAtrDynamicThresholdConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> StochAtrSignal:
        """Return a clean signal state for startup and engine resets."""
        return StochAtrSignal(
            length=self.config.length,
            smooth_k=self.config.smooth_k,
            low_line=self.config.low_line,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        side = self._update_signal(bar)
        return {"long": side == "LONG", "short": side == "SHORT",
                "exit_long": False, "exit_short": False}

    def _update_signal(self, bar: Bar) -> str | None:
        return self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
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
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
