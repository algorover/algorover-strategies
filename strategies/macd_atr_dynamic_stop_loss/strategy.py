from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-atr-dynamic-stop-loss"


def macd_cross_signals(
    previous_delta: float | None,
    current_delta: float,
    close: float,
    ema_value: float,
) -> tuple[bool, bool]:
    """Return the source-equivalent long entry and long exit signals."""
    if previous_delta is None:
        return False, False
    buy = previous_delta <= 0.0 and current_delta > 0.0 and close > ema_value
    sell = previous_delta >= 0.0 and current_delta < 0.0
    return buy, sell


def initial_stop_levels(
    close: float,
    atr: float,
    stop_loss_multiplier: float,
    trail_atr_multiplier: float,
) -> tuple[float, float]:
    """Return ``(fixed_stop, trailing_stop)`` initialized on an entry signal."""
    return (
        close - atr * stop_loss_multiplier,
        close - atr * trail_atr_multiplier,
    )


def ratchet_trailing_stop(
    trailing_stop: float,
    close: float,
    atr: float,
    trail_atr_multiplier: float,
) -> float:
    """Move the trailing stop upward without ever loosening it."""
    return max(trailing_stop, close - atr * trail_atr_multiplier)


class _Macd:
    """MACD built from verified NautilusTrader EMA call sites."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self.previous_delta: float | None = None

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def delta(self) -> float:
        return self.line - float(self.signal.value)

    def update_raw(self, close: float) -> None:
        if self.initialized:
            self.previous_delta = self.delta
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self.previous_delta = None


class MacdAtrDynamicStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_smoothing: PositiveInt = 9
    atr_length: PositiveInt = 14
    stop_loss_multiplier: PositiveFloat = 1.0
    use_trailing_stop: bool = True
    trail_atr_multiplier: PositiveFloat = 2.0
    ema_length: PositiveInt = 20
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class MacdAtrDynamicStopLoss(Strategy):
    """Long-only MACD crossover strategy with an EMA filter and ATR stop.

    The implementation ports FMZ strategy 483072 on two-hour bars. A bullish
    MACD crossover enters only above the EMA, while a bearish crossover exits.
    The stop is initialized from ATR on the entry signal. When trailing is
    enabled, its distance is recalculated from each close and only ratchets up.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed ``order_quantity`` is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot.
    A stop exit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; no entry on that path. After a restart an open long without stop
    state gets its ATR stops rebuilt from the actual average entry price, or is closed
    through the latch when ATR is not ready or no strategy position record exists.
    """

    def __init__(self, config: MacdAtrDynamicStopLossConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_multiplier < 100.0:
            raise ValueError("stop_loss_multiplier must be at least 0.1 and below 100")
        if not 0.1 <= config.trail_atr_multiplier < 100.0:
            raise ValueError("trail_atr_multiplier must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_smoothing),
        )
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._fixed_stop = 0.0
        self._trailing_stop = 0.0
        self._stop_armed = False
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if self._exit_pending or self._position_unprotectable(in_position, is_long, signals):
            if self._latch_exit(in_position):
                self._reset_trade_state()
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy, sell, atr = signals
        close = bar.close.as_double()
        low = bar.low.as_double()
        if is_long and self._fixed_stop <= 0.0 and self._trailing_stop <= 0.0:
            self._rebuild_stops(atr)

        # The prior bar's stop remains active throughout the current bar.
        active_stop = self._active_stop()
        if is_long and self._stop_armed and active_stop > 0.0 and low <= active_stop:
            self._latch_exit(True)
            self._reset_trade_state()
            return

        if is_long:
            if self.config.use_trailing_stop:
                self._trailing_stop = ratchet_trailing_stop(
                    self._trailing_stop,
                    close,
                    atr,
                    float(self.config.trail_atr_multiplier),
                )
            if sell:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade_state()
            else:
                # Pine creates the exit after observing the filled position at bar close.
                self._stop_armed = True
            return

        if buy:
            self._enter(close, atr)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        self._macd.update_raw(close)
        self._atr.handle_bar(bar)
        self._ema.update_raw(close)
        if not self._macd.initialized or not self._atr.initialized or not self._ema.initialized:
            return None
        buy, sell = macd_cross_signals(
            self._macd.previous_delta,
            self._macd.delta,
            close,
            float(self._ema.value),
        )
        if not trade:
            return None
        return buy, sell, float(self._atr.value)

    def _enter(self, close: float, atr: float) -> None:
        quantity = self._quantity(close)
        if quantity is None:
            return
        self._fixed_stop, self._trailing_stop = initial_stop_levels(
            close,
            atr,
            float(self.config.stop_loss_multiplier),
            float(self.config.trail_atr_multiplier),
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _active_stop(self) -> float:
        return self._trailing_stop if self.config.use_trailing_stop else self._fixed_stop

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

    def _position_unprotectable(self, in_position: bool, is_long: bool, signals) -> bool:
        """True for a position the long-only stop logic cannot protect.

        Covers an unexpected short, a net position without a strategy position record,
        and (after a restart) a long without stop state while ATR is not yet ready.
        """
        if not in_position:
            return False
        if not is_long or not self._open_positions():
            return True
        return signals is None and self._fixed_stop <= 0.0 and self._trailing_stop <= 0.0

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_stops(self, atr: float) -> None:
        """Restart recovery: rebuild both ATR stops from the actual average entry price."""
        positions = self._open_positions()
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            return
        self._fixed_stop, self._trailing_stop = initial_stop_levels(
            entry,
            atr,
            float(self.config.stop_loss_multiplier),
            float(self.config.trail_atr_multiplier),
        )
        self._stop_armed = True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_trade_state(self) -> None:
        self._fixed_stop = 0.0
        self._trailing_stop = 0.0
        self._stop_armed = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd.reset()
        self._atr.reset()
        self._ema.reset()
        self._reset_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
