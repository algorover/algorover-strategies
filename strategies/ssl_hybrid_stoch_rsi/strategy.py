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


STRATEGY_SLUG = "ssl-hybrid-stoch-rsi"


class SslHybridStochRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source SSL exit and Stochastic RSI signals."""

    instrument_id: InstrumentId
    bar_type: BarType
    exit_length: PositiveInt = 15
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    take_profit_ticks: PositiveInt = 10000
    stop_loss_ticks: PositiveInt = 10000
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.128638
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.155


class SslHybridStochRsi(Strategy):
    """Trade simultaneous SSL-exit and Stochastic RSI crosses.

    The source uses the HMA exit line only for orders. Its baseline, ATR,
    continuation, and plotting calculations do not affect entries or exits and
    are intentionally omitted. Profit and stop distances retain Pine's tick
    semantics and are evaluated against each completed bar.

    Strategy Refactor V3 (2026-09-26): the fixed 0.1 BTC order maps to the managed
    capital fraction (median BTCUSDT daily close 64319.05 over the benchmark window)
    and every opening order goes through the shared decision with the Runtime exposure
    snapshot. Tick exits are measured from the actual average fill (restart-safe); a hit
    or a net position without a strategy position record latches cancel + reduce-only
    close until flat with nothing pending. An opposite signal closes reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: SslHybridStochRsiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        history_size = config.exit_length + round(config.exit_length**0.5) + 2
        self._high_values: deque[float] = deque(maxlen=history_size)
        self._low_values: deque[float] = deque(maxlen=history_size)
        self._high_hma_raw: deque[float] = deque(maxlen=round(config.exit_length**0.5))
        self._low_hma_raw: deque[float] = deque(maxlen=round(config.exit_length**0.5))
        self._exit_state: int | None = None
        self._previous_close: float | None = None
        self._previous_exit: float | None = None

        self._rsi_previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        rsi_history_size = config.stochastic_length + config.smooth_k + config.smooth_d + 2
        self._rsi_values: deque[float] = deque(maxlen=rsi_history_size)
        self._raw_stochastic_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 1)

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        exit_line = self._update_exit_line(high, low, close)
        self._update_stochastic_rsi(close)
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()

        if trade:
            self._trade(
                close=close,
                bar=bar,
                exit_line=exit_line,
                previous_k=previous_k,
                previous_d=previous_d,
                current_k=current_k,
                current_d=current_d,
            )

        self._previous_close = close
        self._previous_exit = exit_line

    def _trade(
        self,
        *,
        close: float,
        bar: Bar,
        exit_line: float | None,
        previous_k: float | None,
        previous_d: float | None,
        current_k: float | None,
        current_d: float | None,
    ) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        exited = in_position and self._protective_exit_reached(bar, is_long=is_long)
        if self._exit_pending or exited:
            if self._latch_exit(in_position) or exited:
                return
            is_long = is_short = in_position = False
        if (
            exit_line is None
            or self._previous_close is None
            or self._previous_exit is None
            or previous_k is None
            or previous_d is None
            or current_k is None
            or current_d is None
            or self._has_pending()
        ):
            return
        direction = self._signal_direction(
            previous_close=self._previous_close,
            previous_exit=self._previous_exit,
            close=close,
            exit_line=exit_line,
            previous_k=previous_k,
            previous_d=previous_d,
            current_k=current_k,
            current_d=current_d,
        )
        if direction == 0 or (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _update_exit_line(self, high: float, low: float, close: float) -> float | None:
        self._high_values.append(high)
        self._low_values.append(low)
        high_hma = self._update_hma(self._high_values, self._high_hma_raw)
        low_hma = self._update_hma(self._low_values, self._low_hma_raw)
        if high_hma is None or low_hma is None:
            return None
        if close > high_hma:
            self._exit_state = 1
        elif close < low_hma:
            self._exit_state = -1
        if self._exit_state is None:
            return None
        return high_hma if self._exit_state < 0 else low_hma

    def _update_hma(
        self,
        values: deque[float],
        raw_values: deque[float],
    ) -> float | None:
        length = self.config.exit_length
        half_length = max(1, length // 2)
        if len(values) < length:
            return None
        raw = 2.0 * self._weighted_average(list(values)[-half_length:]) - self._weighted_average(
            list(values)[-length:]
        )
        raw_values.append(raw)
        root_length = round(length**0.5)
        if len(raw_values) < root_length:
            return None
        return self._weighted_average(list(raw_values)[-root_length:])

    @staticmethod
    def _weighted_average(values: list[float]) -> float:
        """Return a linearly weighted average with the newest value heaviest."""
        denominator = len(values) * (len(values) + 1) / 2.0
        return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator

    def _update_stochastic_rsi(self, close: float) -> None:
        if self._rsi_previous_close is None:
            self._rsi_previous_close = close
            return
        change = close - self._rsi_previous_close
        self._rsi_previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_length:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_length
            self._average_loss = sum(self._seed_losses) / self.config.rsi_length
        else:
            period = self.config.rsi_length
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + self._average_gain / self._average_loss)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.config.stochastic_length:
            return
        window = list(self._rsi_values)[-self.config.stochastic_length :]
        lowest = min(window)
        highest = max(window)
        stochastic = 0.0 if highest == lowest else 100.0 * (window[-1] - lowest) / (highest - lowest)
        self._raw_stochastic_values.append(stochastic)
        if len(self._raw_stochastic_values) == self.config.smooth_k:
            self._k_values.append(sum(self._raw_stochastic_values) / self.config.smooth_k)

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / self.config.smooth_d

    @staticmethod
    def _signal_direction(
        *,
        previous_close: float,
        previous_exit: float,
        close: float,
        exit_line: float,
        previous_k: float,
        previous_d: float,
        current_k: float,
        current_d: float,
    ) -> int:
        """Return 1 for long, -1 for short, or 0 for no simultaneous cross."""
        exit_cross_up = previous_close <= previous_exit and close > exit_line
        exit_cross_down = previous_exit <= previous_close and exit_line > close
        stochastic_cross_up = previous_k <= previous_d and current_k > current_d
        stochastic_cross_down = previous_k >= previous_d and current_k < current_d
        if exit_cross_up and stochastic_cross_up and current_k < 20.0 and current_d < 20.0:
            return 1
        if exit_cross_down and stochastic_cross_down and current_k > 80.0 and current_d > 80.0:
            return -1
        return 0

    def _protective_exit_reached(self, bar: Bar, *, is_long: bool) -> bool:
        """Source tick take-profit/stop from the actual average fill (restart-safe)."""
        assert self.instrument is not None
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        tick_size = self.instrument.price_increment.as_double()
        if is_long:
            profit = entry + self.config.take_profit_ticks * tick_size
            stop = entry - self.config.stop_loss_ticks * tick_size
            return high >= profit or low <= stop
        profit = entry - self.config.take_profit_ticks * tick_size
        stop = entry + self.config.stop_loss_ticks * tick_size
        return low <= profit or high >= stop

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
        quantity = self._qty(price)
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
        self._high_values.clear()
        self._low_values.clear()
        self._high_hma_raw.clear()
        self._low_hma_raw.clear()
        self._exit_state = None
        self._previous_close = None
        self._previous_exit = None
        self._rsi_previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._raw_stochastic_values.clear()
        self._k_values.clear()
        self._exit_pending = False
        self._deferred_entry = None
