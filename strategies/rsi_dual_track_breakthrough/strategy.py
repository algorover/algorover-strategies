from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def evaluate_signal_conditions(
    rsi_slow: float,
    rsi_fast: float,
    rsi_low: float,
    rsi_high: float,
) -> tuple[bool, bool]:
    """Return the source entry and RSI-exit conditions in source order."""
    buy_condition = rsi_slow <= rsi_low and rsi_fast < rsi_slow
    exit_condition = rsi_slow >= rsi_high and rsi_fast > rsi_slow
    return buy_condition, exit_condition


class _WilderAtr:
    """Small Wilder ATR implementation matching Pine's ``atr`` smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if not self.initialized:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
                self.initialized = True
            return
        self.value = ((self.period - 1) * self.value + true_range) / self.period

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._previous_close = None
        self._seed.clear()


STRATEGY_SLUG = "rsi-dual-track-breakthrough"


def percent_stop_breached(*, average_entry: float, low: float, stop_loss_pct: float) -> bool:
    """Long backstop: the completed bar low trades stop_loss_pct below the average fill."""
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


class RsiDualTrackBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    target_profit_mode: bool = False
    reward_ratio: PositiveFloat = 3.0
    trailing_stop_enabled: bool = True
    atr_length: PositiveInt = 26
    atr_multiplier: PositiveFloat = 2.0
    rsi_slow_length: PositiveInt = 14
    rsi_fast_length: PositiveInt = 10
    rsi_low: PositiveFloat = 40.0
    rsi_high: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class RsiDualTrackBreakthrough(Strategy):
    """Long-only dual-RSI strategy with source-compatible ATR exits.

    FMZ 438011 enters when RSI(14) is at or below the lower rail and RSI(10)
    is below RSI(14). The trailing stop uses the ATR buffer frozen at entry and
    ratchets from bar closes. Both targeted and RSI exits retain the source's
    strict low-price profit test against a current ATR reward buffer.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size``; an always-on ``stop_loss_pct`` backstop from the average fill
    and the source trailing stop latch reduce-only closes until flat. A position
    without recorded entry state (for example after a restart) is closed.
    """

    def __init__(self, config: RsiDualTrackBreakthroughConfig) -> None:
        super().__init__(config)
        if config.rsi_low >= config.rsi_high:
            raise ValueError("rsi_low must be less than rsi_high")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be >= 0.01")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._rsi_slow = RelativeStrengthIndex(
            int(config.rsi_slow_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_fast = RelativeStrengthIndex(
            int(config.rsi_fast_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._atr = _WilderAtr(int(config.atr_length))
        self._entry_price: float | None = None
        self._trailing_buffer = 0.0
        self._stop_loss_price = 0.0
        self._bars_since_entry = 0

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        indicator_values = self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exits run before indicator readiness and pending-order checks.
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long and (self._entry_price is None or self._backstop_hit(low)):
            self._latch_exit(True)
            return
        if indicator_values is None:
            return
        rsi_slow, rsi_fast, atr = indicator_values

        if is_long:
            self._bars_since_entry += 1
            self._stop_loss_price = max(
                self._stop_loss_price,
                close - self._trailing_buffer,
            )
        elif not self._has_pending():
            self._clear_position_state()

        buy_condition, exit_condition = evaluate_signal_conditions(
            rsi_slow,
            rsi_fast,
            float(self.config.rsi_low),
            float(self.config.rsi_high),
        )

        if not is_long and not self._has_pending() and buy_condition:
            entry_atr_buffer = atr * float(self.config.atr_multiplier)
            if self._submit_entry(close):
                self._entry_price = close
                self._trailing_buffer = entry_atr_buffer
                self._stop_loss_price = close - entry_atr_buffer
                self._bars_since_entry = 0
            return

        if not is_long or self._entry_price is None:
            return

        if (
            self.config.trailing_stop_enabled
            and close <= self._stop_loss_price
            and (close > self._entry_price or self._bars_since_entry > 0)
        ):
            self._latch_exit(True)
            return

        reward_buffer = atr * float(self.config.atr_multiplier) * float(self.config.reward_ratio)
        take_profit_long = low > self._entry_price + reward_buffer
        if self.config.target_profit_mode and take_profit_long:
            self._close_position()
            return
        if exit_condition and take_profit_long:
            self._close_position()

    def _update_indicators(self, bar: Bar) -> tuple[float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._rsi_slow.update_raw(close)
        self._rsi_fast.update_raw(close)
        self._atr.update(high, low, close)
        if not self._rsi_slow.initialized or not self._rsi_fast.initialized or not self._atr.initialized:
            return None
        return float(self._rsi_slow.value), float(self._rsi_fast.value), self._atr.value

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _backstop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        return percent_stop_breached(
            average_entry=float(positions[0].avg_px_open), low=low,
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_position_state()
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _submit_entry(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        return True

    def _quantity(self, price: float):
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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_position_state()

    def _clear_position_state(self) -> None:
        self._entry_price = None
        self._trailing_buffer = 0.0
        self._stop_loss_price = 0.0
        self._bars_since_entry = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._rsi_slow.reset()
        self._rsi_fast.reset()
        self._atr.reset()
        self._clear_position_state()
