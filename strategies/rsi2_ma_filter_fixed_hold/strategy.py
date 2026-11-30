from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def entry_signal(
    previous_rsi: float,
    current_rsi: float,
    close: float,
    moving_average: float,
    rsi_buy_level: float,
    use_ma_filter: bool,
) -> bool:
    """Return the FMZ long-entry signal for a completed bar."""
    ma_allowed = close > moving_average if use_ma_filter else True
    return previous_rsi < rsi_buy_level and current_rsi > previous_rsi and ma_allowed


def exit_signal(bars_held: int, max_bars_to_hold: int) -> bool:
    """Return whether the source bar counter has reached its exit threshold."""
    return bars_held >= max_bars_to_hold


STRATEGY_SLUG = "rsi2-ma-filter-fixed-hold"


class Rsi2MaFilterFixedHoldConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 2
    rsi_buy_level: float = 25.0
    max_bars_to_hold: PositiveInt = 5
    ma_period: PositiveInt = 50
    use_ma_filter: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Rsi2MaFilterFixedHold(Strategy):
    """Daily RSI reversal strategy with an SMA filter and fixed-bar exit.

    The source enters long when the prior RSI is below its buy level and the
    current RSI rises, optionally requiring the close above the current SMA.
    Its entry bar is counted as the first held bar, so the fixed exit is sent
    when that counter reaches ``max_bars_to_hold``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, added
    percent stop from the actual average entry with an exit latch, reduce-only exits.
    """

    def __init__(self, config: Rsi2MaFilterFixedHoldConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.rsi_buy_level <= 100.0:
            raise ValueError("rsi_buy_level must be between 0 and 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_rsi: float | None = None
        self._ma_values: deque[float] = deque()
        self._ma_sum = 0.0
        self._bars_held: int | None = None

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
            close = data.close.as_double()
            self._advance_rsi(close)
            self._advance_sma(close)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous_rsi = self._previous_rsi
        current_rsi = self._advance_rsi(close)
        moving_average = self._advance_sma(close)
        if self._risk_exit(bar):
            self._bars_held = None
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if (
            self._bars_held is None
            and not is_long
            and previous_rsi is not None
            and current_rsi is not None
            and moving_average is not None
            and entry_signal(
                previous_rsi,
                current_rsi,
                close,
                moving_average,
                self.config.rsi_buy_level,
                self.config.use_ma_filter,
            )
            and not self._has_pending_orders()
        ):
            if self._submit_entry(close):
                self._bars_held = 0

        if self._bars_held is None:
            return

        self._bars_held += 1
        if exit_signal(self._bars_held, int(self.config.max_bars_to_hold)) and is_long:
            if not self._has_pending_orders():
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_held = None

    def _advance_rsi(self, close: float) -> float | None:
        if self._rsi.initialized:
            self._previous_rsi = float(self._rsi.value)
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        return float(self._rsi.value)

    def _advance_sma(self, close: float) -> float | None:
        period = int(self.config.ma_period)
        self._ma_values.append(close)
        self._ma_sum += close
        if len(self._ma_values) > period:
            self._ma_sum -= self._ma_values.popleft()
        if len(self._ma_values) < period:
            return None
        return self._ma_sum / period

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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._rsi.reset()
        self._previous_rsi = None
        self._ma_values.clear()
        self._ma_sum = 0.0
        self._bars_held = None
