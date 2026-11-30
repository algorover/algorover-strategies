from __future__ import annotations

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


STRATEGY_SLUG = "rsi-reversal-breakout"


class WilderAverage:
    """Track Pine's RMA using an SMA seed followed by recursive updates."""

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


class RsiState:
    """Calculate Pine-compatible RSI values from a completed price series."""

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


class ExponentialMovingAverage:
    """Calculate Pine's EMA using the first source value as its seed."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.length = length
        self.value: float | None = None
        self.alpha = 2.0 / (length + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


def signal_for_values(
    *,
    rsi: float,
    close: float,
    ema: float | None,
    overbought: float,
    oversold: float,
    direction_mode: str,
    use_ema_filter: bool,
) -> str | None:
    """Return the source's level-triggered direction for a completed bar."""
    if direction_mode not in {"normal", "flipped"}:
        raise ValueError(f"Unsupported direction mode: {direction_mode}")
    if use_ema_filter and ema is None:
        return None
    above_ema = not use_ema_filter or close > ema
    below_ema = not use_ema_filter or close < ema
    if direction_mode == "normal":
        if rsi > overbought and above_ema:
            return "LONG"
        if rsi < oversold and below_ema:
            return "SHORT"
    else:
        if rsi < oversold and above_ema:
            return "LONG"
        if rsi > overbought and below_ema:
            return "SHORT"
    return None


def protective_exit_hit(
    *,
    is_long: bool,
    high: float,
    low: float,
    entry_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> bool:
    """Return whether a completed bar touched either source protective level."""
    if is_long:
        return low <= entry_price * (1.0 - stop_loss_pct / 100.0) or high >= entry_price * (
            1.0 + take_profit_pct / 100.0
        )
    return high >= entry_price * (1.0 + stop_loss_pct / 100.0) or low <= entry_price * (
        1.0 - take_profit_pct / 100.0
    )


def source_price(bar: Bar, name: str) -> float:
    """Return one of the price sources exposed by the FMZ inputs."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    values = {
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
        return values[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class RsiReversalBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 431498 RSI reversal breakout execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    rsi_length: PositiveInt = 12
    rsi_source: str = "close"
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    direction_mode: str = "normal"
    use_ema_filter: bool = False
    ema_length: PositiveInt = 15
    ema_source: str = "close"
    enable_take_profit: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.015


class RsiReversalBreakout(Strategy):
    """Trade FMZ 431498 RSI extremes with optional EMA and protective exits.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``order_cash`` 10000 notional, now ``order_fraction`` 0.01 of initial capital x leverage
    10). An opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the port reversed with one
    double-size netting order). The source stop was disabled by default; ``stop_loss_pct``
    is now always active from the actual average fill on completed bars. It, or a net
    position without a strategy position record, cancels orders and latches reduce-only
    closes until actually flat with nothing pending; no entry on that path. The optional
    take-profit keeps the source first-observed-close reference.
    """

    def __init__(self, config: RsiReversalBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.direction_mode not in {"normal", "flipped"}:
            raise ValueError(f"Unsupported direction mode: {config.direction_mode}")
        self.signal_bar_type = config.bar_type
        self.rsi = RsiState(config.rsi_length)
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.tracked_side: str | None = None
        self.tracked_entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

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
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        rsi = self.rsi.update(source_price(bar, self.config.rsi_source))
        ema = self.ema.update(source_price(bar, self.config.ema_source))
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._synchronize_position(close)
        in_position = self.tracked_side is not None
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            self.tracked_side = None
            self.tracked_entry_price = None
            if self._latch_exit(in_position):
                return
        elif self._take_profit_is_due(bar):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.tracked_side = None
            self.tracked_entry_price = None
            return
        if rsi is None or self._has_pending_orders():
            return
        side = signal_for_values(
            rsi=rsi,
            close=close,
            ema=ema,
            overbought=self.config.overbought,
            oversold=self.config.oversold,
            direction_mode=self.config.direction_mode,
            use_ema_filter=self.config.use_ema_filter,
        )
        if side is not None:
            self._submit_signal(side, close)

    def _synchronize_position(self, close: float) -> None:
        """Track the first observed fill price for completed-bar take-profit checks."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = "LONG" if is_long else "SHORT" if is_short else None
        if side != self.tracked_side:
            self.tracked_side = side
            self.tracked_entry_price = close if side is not None else None

    def _take_profit_is_due(self, bar: Bar) -> bool:
        if not self.config.enable_take_profit:
            return False
        if self.tracked_side is None or self.tracked_entry_price is None:
            return False
        target = float(self.config.take_profit_pct)
        entry = self.tracked_entry_price
        if self.tracked_side == "LONG":
            return bar.high.as_double() * 100.0 >= entry * (100.0 + target)
        return bar.low.as_double() * 100.0 <= entry * (100.0 - target)

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    _has_pending = _has_pending_orders

    def _submit_signal(self, side: str, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, close)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: str, close: float) -> None:
        """Submit one managed opening order for the signal side."""
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self.tracked_side = None
        self.tracked_entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
