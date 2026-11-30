from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "stoch-rsi-cross-bar-bracket-long"


class _PineStochRsi:
    """Pine-style stochastic RSI on a 0–100 Wilder RSI."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._rsi_values: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self._prev_value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> tuple[bool, bool]:
        """Return crossover/crossunder flags after updating stoch."""
        prev = self._prev_value
        self._update(close)
        if prev is None or self.value is None:
            return False, False
        crossed_up = prev <= 0.0 and self.value > 0.0
        crossed_down = prev >= 0.0 and self.value < 0.0
        return crossed_up, crossed_down

    def crossover(self, level: float) -> bool:
        prev = self._prev_value
        if prev is None or self.value is None:
            return False
        return prev <= level and self.value > level

    def crossunder(self, level: float) -> bool:
        prev = self._prev_value
        if prev is None or self.value is None:
            return False
        return prev >= level and self.value < level

    def _update(self, close: float) -> None:
        rsi = self._rsi(close)
        if rsi is None:
            return
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self._length:
            return
        low = min(self._rsi_values)
        high = max(self._rsi_values)
        if high == low:
            stoch = 0.0
        else:
            stoch = (rsi - low) / (high - low) * 100.0
        self._prev_value = self.value
        self.value = stoch

    def _rsi(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self._length:
                return None
            self._avg_gain = sum(self._seed_gains) / self._length
            self._avg_loss = sum(self._seed_losses) / self._length
        else:
            self._avg_gain = (
                self._avg_gain * (self._length - 1) + gain
            ) / self._length
            self._avg_loss = (
                self._avg_loss * (self._length - 1) + loss
            ) / self._length
        if self._avg_loss == 0.0:
            return 100.0 if self._avg_gain > 0.0 else 0.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._prev_close = None
        self._avg_gain = None
        self._avg_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self.value = None
        self._prev_value = None


class StochRsiCrossBarBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiCrossBarBracketLong(Strategy):
    """Stochastic RSI cross long with bar high/low bracket exit.

    FMZ index 5061 (Moving-Average-and-Stochastic-RSI-Strategy.md). Executable
    Pine uses only ``crossover(stoch, oversold)`` entry and
    ``crossunder(stoch, overbought)`` exit with ``stop=low`` and ``limit=high``
    from the buy bar; SMA inputs are plot-only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL`` (narrative 3m ignored).

    Changelog 2026-08-20: call ``_PineStochRsi._update`` on each live bar
    before signal checks (warmup already updated via ``on_historical_data``).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Bracket hits cancel open orders and latch reduce-only closes until flat with nothing
    pending (no entry on that bar). A position without recorded bracket state (for
    example after a restart), without a strategy record, or an unexpected short is
    closed, because the source stop is the entry bar's low, not a preset distance.
    """

    def __init__(self, config: StochRsiCrossBarBracketLongConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._stoch = _PineStochRsi(int(config.stoch_length))
        self._vol_stop: float | None = None
        self._take_profit: float | None = None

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
            self._stoch._update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._stoch._update(close)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = False
        if in_position and not self._exit_pending:
            if (
                is_short
                or self._fill_price() is None
                or self._vol_stop is None
                or self._take_profit is None
            ):
                # Unexpected short, no strategy record or no bracket state: never hold.
                risk_exit = True
            else:
                risk_exit = low <= self._vol_stop or high >= self._take_profit
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            self._clear_bracket()
            is_long = False
        buy = self._stoch.crossover(float(self.config.oversold))
        sell = self._stoch.crossunder(float(self.config.overbought))
        if sell and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            return
        if self._has_pending():
            return
        if buy and not is_long:
            self._enter(close, low, high)

    def _clear_bracket(self) -> None:
        self._vol_stop = None
        self._take_profit = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float, stop: float, target: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        # Source bracket: stop at the buy bar low, limit at the buy bar high.
        self._vol_stop = stop
        self._take_profit = target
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

    def _fill_price(self) -> float | None:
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, close: float, *, trade: bool) -> bool:
        """Synthetic-bar helper for unit tests."""
        self._stoch._update(close)
        if not self._stoch.initialized:
            return False
        if not trade:
            return False
        return self._stoch.crossover(float(self.config.oversold))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        self._clear_bracket()
        self._exit_pending = False
