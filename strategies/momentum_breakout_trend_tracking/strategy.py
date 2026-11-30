from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible WMA, or None before a complete window exists."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the FMZ source's default WMA-based Hull moving average."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, int(math.floor(math.sqrt(length) + 0.5)))
    if len(values) < length + root_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        synthetic.append(2.0 * half - full)
    return weighted_moving_average(synthetic, root_length)


class WilderAverage:
    """Track Pine's RMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Track RSI with Pine-compatible Wilder averages."""

    def __init__(self, length: int) -> None:
        self.previous: float | None = None
        self.gains = WilderAverage(length)
        self.losses = WilderAverage(length)

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_gain = self.gains.update(max(change, 0.0))
        average_loss = self.losses.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


def breakout_signal(
    *,
    current_hull: float,
    hull_two_bars_ago: float,
    previous_bull: bool | None,
    previous_bear: bool | None,
    atr_rsi: float | None,
) -> tuple[str | None, bool, bool]:
    """Return ``(signal, bull_state, bear_state)`` for the completed bar."""
    bull = current_hull > hull_two_bars_ago
    bear = current_hull < hull_two_bars_ago
    atr_valid = atr_rsi is not None and atr_rsi > 50.0
    if atr_valid and bull and previous_bull is False:
        return "LONG", bull, bear
    if atr_valid and bear and previous_bear is False:
        return "SHORT", bull, bear
    return None, bull, bear


class MomentumBreakoutSignal:
    """Convert completed bars into the source's HMA-turn and ATR-RSI signals."""

    def __init__(self, *, length: int, length_multiplier: float, atr_length: int, atr_rsi_length: int) -> None:
        effective_length = int(length * length_multiplier)
        if effective_length < 1:
            raise ValueError("effective Hull length must be positive")
        self.length = effective_length
        capacity = effective_length + int(math.sqrt(effective_length)) + 4
        self.sources: deque[float] = deque(maxlen=capacity)
        self.hull_values: deque[float | None] = deque(maxlen=3)
        self.previous_close: float | None = None
        self.atr = WilderAverage(atr_length)
        self.atr_rsi = PineRsi(atr_rsi_length)
        self.previous_bull: bool | None = None
        self.previous_bear: bool | None = None

    def update(self, *, source: float, high: float, low: float, close: float) -> str | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        self.previous_close = close
        atr = self.atr.update(true_range)
        atr_rsi = self.atr_rsi.update(atr) if atr is not None else None

        self.sources.append(source)
        hull = hull_moving_average(list(self.sources), self.length)
        self.hull_values.append(hull)
        if len(self.hull_values) < 3 or any(value is None for value in self.hull_values):
            return None
        current_hull = self.hull_values[-1]
        hull_two_bars_ago = self.hull_values[0]
        assert current_hull is not None and hull_two_bars_ago is not None
        signal, bull, bear = breakout_signal(
            current_hull=current_hull,
            hull_two_bars_ago=hull_two_bars_ago,
            previous_bull=self.previous_bull,
            previous_bear=self.previous_bear,
            atr_rsi=atr_rsi,
        )
        self.previous_bull = bull
        self.previous_bear = bear
        return signal


def source_price(bar: Bar, name: str) -> float:
    """Return one of the price sources exposed by the FMZ input."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


STRATEGY_SLUG = "momentum-breakout-trend-tracking"


class MomentumBreakoutTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 431212 execution configuration for its active trading conditions."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-MINUTE-LAST-INTERNAL"
    source: str = "hlc3"
    hull_length: PositiveInt = 55
    hull_length_multiplier: PositiveFloat = 1.0
    atr_length: PositiveInt = 7
    atr_rsi_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class MomentumBreakoutTrendTracking(Strategy):
    """Reverse on a new HMA direction when ATR momentum RSI exceeds 50.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed 1-unit order (and
    the doubled netting reversal) is replaced by the shared capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` maps 1 HYPE at the
    benchmark-window median close at leverage 10). Entries keep the source GTC limit at
    the signal-bar close. A reversal closes the opposite position reduce-only first and
    opens only once flat with nothing pending. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending; no entry on that path. A position without a strategy
    position record (for example after a restart) is closed.
    """

    def __init__(self, config: MomentumBreakoutTrendTrackingConfig) -> None:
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
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> MomentumBreakoutSignal:
        """Return fresh indicator state for startup and engine resets."""
        return MomentumBreakoutSignal(
            length=self.config.hull_length,
            length_multiplier=self.config.hull_length_multiplier,
            atr_length=self.config.atr_length,
            atr_rsi_length=self.config.atr_rsi_length,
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
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            # A reversal that could not open before the next bar is stale; the new bar decides.
            self._deferred_entry = None
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        side = self.signal.update(
            source=source_price(bar, self.config.source),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders or self._risk_exit(bar):
            return
        if side is None or self._has_pending():
            return
        order_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
        self._reverse_to(order_side, bar.close.as_double())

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

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit the source's GTC limit at the signal-bar close with managed sizing."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=self.instrument.make_price(price),
                time_in_force=TimeInForce.GTC,
            ),
        )

    def _quantity(self, price: float):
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
