from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "squeeze-momentum-indicator"


class SqueezeMomentumIndicatorStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the daily Squeeze Momentum migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    kc_length: PositiveInt = 14
    kc_multiplier: PositiveFloat = 1.5
    use_true_range: bool = True
    warmup_days: PositiveInt = 28
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class SqueezeMomentumIndicatorStrategy(Strategy):
    """Reverse positions at the source momentum histogram turning points.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    ``trade_size`` of 1 BTC maps to ``order_fraction`` 0.6392 of ``initial_capital x
    leverage`` (1 x median daily BTCUSDT close 63924.6 over 2026-05-22..2026-08-20 /
    100000 at leverage 1). A reversal closes reduce-only first and opens the new side only
    in ``on_position_closed`` once the account is flat with no pending orders; the side is
    read from the portfolio, so a restart never adds to an existing position. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: SqueezeMomentumIndicatorStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        window = max(config.bb_length, config.kc_length)
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._highs: deque[float] = deque(maxlen=window)
        self._lows: deque[float] = deque(maxlen=window)
        self._closes: deque[float] = deque(maxlen=window)
        self._ranges: deque[float] = deque(maxlen=config.kc_length)
        self._source_values: deque[float] = deque(maxlen=config.kc_length)
        self._previous_close: float | None = None
        self._previous_momentum: float | None = None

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
            momentum = self._update(data)
            if momentum is not None:
                self._previous_momentum = momentum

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

    def _signals(self, bar: Bar) -> dict[str, bool]:
        momentum = self._update(bar)
        direction = self._signal_direction(momentum, self._previous_momentum)
        if momentum is not None:
            self._previous_momentum = momentum
        return {"long": direction == 1, "short": direction == -1,
                "exit_long": False, "exit_short": False}

    def _update(self, bar: Bar) -> float | None:
        """Update all source series and return the current linear-regression value."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.config.use_true_range and self._previous_close is not None:
            bar_range = max(high - low, abs(high - self._previous_close), abs(low - self._previous_close))
        else:
            bar_range = high - low
        self._previous_close = close
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._ranges.append(bar_range)

        if len(self._closes) >= self.config.bb_length and len(self._ranges) >= self.config.kc_length:
            self._squeeze_state()
        if len(self._closes) < self.config.kc_length:
            return None

        kc_closes = list(self._closes)[-self.config.kc_length :]
        highest = max(list(self._highs)[-self.config.kc_length :])
        lowest = min(list(self._lows)[-self.config.kc_length :])
        center = (((highest + lowest) / 2.0) + (sum(kc_closes) / self.config.kc_length)) / 2.0
        self._source_values.append(close - center)
        if len(self._source_values) < self.config.kc_length:
            return None
        return self._linear_regression(list(self._source_values))

    def _squeeze_state(self) -> int:
        """Return -1 for on, 1 for off, or 0 for neither squeeze state."""
        bb_closes = list(self._closes)[-self.config.bb_length :]
        basis = sum(bb_closes) / self.config.bb_length
        variance = sum((value - basis) ** 2 for value in bb_closes) / self.config.bb_length
        # The FMZ source intentionally uses kc_multiplier for Bollinger deviation.
        deviation = self.config.kc_multiplier * sqrt(variance)
        kc_closes = list(self._closes)[-self.config.kc_length :]
        middle = sum(kc_closes) / self.config.kc_length
        range_mean = sum(self._ranges) / self.config.kc_length
        lower_bb = basis - deviation
        upper_bb = basis + deviation
        lower_kc = middle - range_mean * self.config.kc_multiplier
        upper_kc = middle + range_mean * self.config.kc_multiplier
        if lower_bb > lower_kc and upper_bb < upper_kc:
            return -1
        if lower_bb < lower_kc and upper_bb > upper_kc:
            return 1
        return 0

    @staticmethod
    def _linear_regression(values: list[float]) -> float:
        """Return the least-squares line value at the newest sample."""
        count = len(values)
        x_mean = (count - 1) / 2.0
        y_mean = sum(values) / count
        denominator = sum((index - x_mean) ** 2 for index in range(count))
        slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator
        return y_mean + slope * ((count - 1) - x_mean)

    @staticmethod
    def _signal_direction(momentum: float | None, previous: float | None) -> int:
        """Return the source entry direction as -1, 0, or 1."""
        if momentum is None or previous is None:
            return 0
        if momentum > 0.0 and momentum < previous:
            return -1
        if momentum < 0.0 and momentum > previous:
            return 1
        return 0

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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._ranges.clear()
        self._source_values.clear()
        self._previous_close = None
        self._previous_momentum = None
        self._exit_pending = False
        self._deferred_entry = None
