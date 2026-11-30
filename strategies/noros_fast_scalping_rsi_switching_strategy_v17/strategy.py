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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "noros-fast-scalping-rsi-switching-strategy-v17"


def _average(values: list[float]) -> float:
    """Return the arithmetic mean, or zero when no values are available."""
    return sum(values) / len(values) if values else 0.0


def _all_active(values: list[int], period: int) -> bool:
    """Match Pine's completed-window sma(binary, period) == 1 expression."""
    return len(values) >= period and sum(values[-period:]) == period


def source_signals(
    *,
    open_price: float,
    close_price: float,
    rsi_value: float,
    body_history: list[float],
    direction_history: list[int],
    rsi_up_history: list[int],
    rsi_down_history: list[int],
    min_history: list[int],
    max_history: list[int],
    close_history: list[float],
    position_quantity: float,
    position_average_price: float,
    use_fast_rsi: bool,
    use_min_max: bool,
    use_bar_color: bool,
    use_sma_filter: bool,
    sma_period: int,
    rsi_limit: float,
    rsi_bars: int,
    min_max_bars: int,
) -> tuple[bool, bool, bool]:
    """Return the source long, short, and exit decisions for one closed bar."""
    direction = (close_price > open_price) - (close_price < open_price)
    body = abs(close_price - open_price)
    average_body = _average(body_history[-10:])
    upper_limit = 100.0 - rsi_limit

    fast_long = (
        direction == -1
        and (position_quantity == 0.0 or close_price < position_average_price)
        and _all_active(rsi_down_history, rsi_bars)
        and body > average_body / 5.0
        and use_fast_rsi
    )
    fast_short = (
        direction == 1
        and (position_quantity == 0.0 or close_price > position_average_price)
        and _all_active(rsi_up_history, rsi_bars)
        and body > average_body / 5.0
        and use_fast_rsi
    )

    moving_average = _average(close_history[-sma_period:])
    min_max_long = (
        _all_active(min_history, min_max_bars)
        and (close_price > moving_average or not use_sma_filter)
        and rsi_value < 70.0
        and use_min_max
    )
    min_max_short = (
        _all_active(max_history, min_max_bars)
        and (close_price < moving_average or not use_sma_filter)
        and rsi_value > 30.0
        and use_min_max
    )
    color_long = (
        len(direction_history) >= 2
        and direction_history[-2:] == [-1, -1]
        and use_bar_color
    )
    color_short = (
        len(direction_history) >= 2
        and direction_history[-2:] == [1, 1]
        and use_bar_color
    )

    exit_position = (
        (
            position_quantity > 0.0
            and rsi_value > rsi_limit
            and direction == 1
        )
        or (
            position_quantity < 0.0
            and rsi_value < upper_limit
            and direction == -1
        )
    ) and body > average_body / 2.0
    return (
        fast_long or min_max_long or color_long,
        fast_short or min_max_short or color_short,
        exit_position,
    )


class NorosFastScalpingRsiSwitchingStrategyV17Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable FMZ inputs and managed sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    use_fast_rsi: bool = True
    use_min_max: bool = True
    use_bar_color: bool = True
    use_sma_filter: bool = False
    sma_period: PositiveInt = 20
    fast_rsi_period: PositiveInt = 7
    rsi_limit: PositiveFloat = 30.0
    rsi_bars: PositiveInt = 1
    min_max_bars: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class NorosFastScalpingRsiSwitchingStrategyV17(Strategy):
    """Bar-close implementation of FMZ strategy 436252.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``capital_percent``). The source percent-of-equity target (``capital_percent`` 100)
    maps to order_fraction 1.0. A reversal closes reduce-only first and opens a newly
    sized position only in ``on_position_closed`` once flat with nothing pending (the
    source reused the old quantity in one netting order). Position direction and average
    price come from the portfolio/cache instead of locally tracked fills. The RSI exit
    is not a loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position
    without a strategy position record is closed. Risk exits latch until flat with
    nothing pending; stop closes positions reduce-only.
    """

    def __init__(self, config: NorosFastScalpingRsiSwitchingStrategyV17Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.fast_rsi_period, MovingAverageType.WILDER)
        history_size = max(10, config.sma_period, config.rsi_bars, config.min_max_bars) + 1
        self._opens: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._bodies: deque[float] = deque(maxlen=history_size)
        self._directions: deque[int] = deque(maxlen=history_size)
        self._rsi_up: deque[int] = deque(maxlen=history_size)
        self._rsi_down: deque[int] = deque(maxlen=history_size)
        self._min_signals: deque[int] = deque(maxlen=history_size)
        self._max_signals: deque[int] = deque(maxlen=history_size)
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_indicators(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not self.rsi.initialized or self._has_pending() or len(self._bodies) < 10:
            return

        long_signal, short_signal, exit_signal = self._signals(is_long, is_short)
        close_price = self._closes[-1]
        if exit_signal and (is_long or is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # Pine evaluates the short block after the long block, so short wins ties.
        if short_signal and self.config.enable_short:
            self._target(OrderSide.SELL, close_price, is_long, is_short)
        elif long_signal and self.config.enable_long:
            self._target(OrderSide.BUY, close_price, is_long, is_short)

    def _signals(self, is_long: bool, is_short: bool) -> tuple[bool, bool, bool]:
        position_quantity = 0.0
        position_average_price = 0.0
        if is_long or is_short:
            position_quantity = float(self.portfolio.net_position(self.config.instrument_id))
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if positions:
                position_average_price = float(positions[0].avg_px_open)
        return source_signals(
            open_price=self._opens[-1],
            close_price=self._closes[-1],
            rsi_value=self.rsi.value * 100.0,
            body_history=list(self._bodies),
            direction_history=list(self._directions),
            rsi_up_history=list(self._rsi_up),
            rsi_down_history=list(self._rsi_down),
            min_history=list(self._min_signals),
            max_history=list(self._max_signals),
            close_history=list(self._closes),
            position_quantity=position_quantity,
            position_average_price=position_average_price,
            use_fast_rsi=self.config.use_fast_rsi,
            use_min_max=self.config.use_min_max,
            use_bar_color=self.config.use_bar_color,
            use_sma_filter=self.config.use_sma_filter,
            sma_period=self.config.sma_period,
            rsi_limit=self.config.rsi_limit,
            rsi_bars=self.config.rsi_bars,
            min_max_bars=self.config.min_max_bars,
        )

    def _target(self, side: OrderSide, price: float, is_long: bool, is_short: bool) -> None:
        """Open when flat; reverse by closing first; ignore a same-side signal."""
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._flip(side, price)
        else:
            self._enter(side, price)

    def _update_indicators(self, bar: Bar) -> None:
        """Update rolling values in Pine evaluation order for a completed bar."""
        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        direction = (close_price > open_price) - (close_price < open_price)
        previous_open = self._opens[-1] if self._opens else open_price
        previous_close = self._closes[-1] if self._closes else close_price

        self.rsi.update_raw(close_price)
        rsi_value = self.rsi.value * 100.0
        self._opens.append(open_price)
        self._closes.append(close_price)
        self._bodies.append(abs(close_price - open_price))
        self._directions.append(direction)
        self._rsi_up.append(int(rsi_value > 100.0 - self.config.rsi_limit))
        self._rsi_down.append(int(rsi_value < self.config.rsi_limit))

        previous_direction = self._directions[-2] if len(self._directions) >= 2 else 0
        self._min_signals.append(
            int(
                min(close_price, open_price) < min(previous_close, previous_open)
                and direction == -1
                and previous_direction == -1
            )
        )
        self._max_signals.append(
            int(
                max(close_price, open_price) > max(previous_close, previous_open)
                and direction == 1
                and previous_direction == 1
            )
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._entry_quantity(price)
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

    def _entry_quantity(self, price: float):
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
        self.rsi.reset()
        for history in (
            self._opens,
            self._closes,
            self._bodies,
            self._directions,
            self._rsi_up,
            self._rsi_down,
            self._min_signals,
            self._max_signals,
        ):
            history.clear()
        self._exit_pending = False
        self._deferred_entry = None
