from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-macd-cross-period-dynamic-trading"


class SourceEma:
    """Return a Pine-style EMA seeded by the first source value."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, source: float) -> float:
        self.value = (
            source
            if self.value is None
            else self.alpha * source + (1.0 - self.alpha) * self.value
        )
        return self.value

    def reset(self) -> None:
        self.value = None


class SourceMacd:
    """Calculate the Pine MACD line and its EMA signal line."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        if fast_length >= slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.fast_ema = SourceEma(fast_length)
        self.slow_ema = SourceEma(slow_length)
        self.signal_ema = SourceEma(signal_length)

    def update(self, close: float) -> tuple[float, float]:
        """Return ``(macd_line, signal_line)`` for the current close."""
        macd_line = self.fast_ema.update(close) - self.slow_ema.update(close)
        return macd_line, self.signal_ema.update(macd_line)

    def reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()


def source_signals(
    *,
    rsi: float,
    macd_line: float,
    signal_line: float,
    previous_macd_line: float,
    previous_signal_line: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` from the FMZ close-bar rules."""
    crossed_up = macd_line > signal_line and previous_macd_line <= previous_signal_line
    crossed_down = macd_line < signal_line and previous_macd_line >= previous_signal_line
    return rsi < rsi_oversold and crossed_up, rsi > rsi_overbought and crossed_down


def exit_prices(
    *,
    signal_close: float,
    is_long: bool,
    take_profit_percent: float,
    stop_loss_percent: float,
) -> tuple[float, float]:
    """Return ``(take_profit, stop_loss)`` anchored to the signal-bar close."""
    take_profit_ratio = take_profit_percent / 100.0
    stop_loss_ratio = stop_loss_percent / 100.0
    if is_long:
        return (
            signal_close * (1.0 + take_profit_ratio),
            signal_close * (1.0 - stop_loss_ratio),
        )
    return (
        signal_close * (1.0 - take_profit_ratio),
        signal_close * (1.0 + stop_loss_ratio),
    )


class RsiMacdCrossPeriodDynamicTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 489658 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    take_profit_percent: PositiveFloat = 5.0
    stop_loss_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.0078e-05


class RsiMacdCrossPeriodDynamicTradingStrategy(Strategy):
    """Trade RSI-confirmed MACD crosses with percentage exits from the actual entry.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source fixed 1 SOL
    becomes an ``order_fraction`` of initial capital x leverage). The take-profit and stop
    percentages are measured from the actual average entry price, so they survive a
    restart; a position without a strategy record is closed. An exit cancels open orders
    and latches reduce-only closes until actually flat with nothing pending. The source
    one-order reversal (quantity plus open size) becomes close-first: the new side opens in
    ``on_position_closed`` only once flat with no pending orders.
    """

    def __init__(self, config: RsiMacdCrossPeriodDynamicTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_length,
            ma_type=MovingAverageType.WILDER,
        )
        self.macd = SourceMacd(config.macd_fast, config.macd_slow, config.macd_signal)
        self._previous_macd_line: float | None = None
        self._previous_signal_line: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        macd_line, signal_line = self.macd.update(close)
        self.rsi.update_raw(close)
        previous_macd_line = self._previous_macd_line
        previous_signal_line = self._previous_signal_line
        self._previous_macd_line = macd_line
        self._previous_signal_line = signal_line
        if (
            not allow_orders
            or not self.rsi.initialized
            or previous_macd_line is None
            or previous_signal_line is None
        ):
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_reached(bar, is_long=is_long)
        if self._exit_pending or exit_hit:
            # The exit bar never enters (as in the source).
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        long_signal, short_signal = source_signals(
            rsi=self.rsi.value * 100.0,
            macd_line=macd_line,
            signal_line=signal_line,
            previous_macd_line=previous_macd_line,
            previous_signal_line=previous_signal_line,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
        )
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _exit_reached(self, bar: Bar, *, is_long: bool) -> bool:
        """Source take-profit / stop-loss percentages from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        tp = float(self.config.take_profit_percent)
        sl = float(self.config.stop_loss_percent)
        if is_long:
            return high * 100.0 >= entry * (100.0 + tp) or low * 100.0 <= entry * (100.0 - sl)
        return low * 100.0 <= entry * (100.0 - tp) or high * 100.0 >= entry * (100.0 + sl)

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
        if quantity is None:
            return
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
        self.macd.reset()
        self.rsi.reset()
        self._previous_macd_line = None
        self._previous_signal_line = None
        self._exit_pending = False
        self._deferred_entry = None
