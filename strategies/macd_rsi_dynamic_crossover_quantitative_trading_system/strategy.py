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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-dynamic-crossover-quantitative-trading-system"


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

    def __init__(self, fast_length: int, slow_length: int, signal_smoothing: int) -> None:
        if fast_length >= slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.fast_ema = SourceEma(fast_length)
        self.slow_ema = SourceEma(slow_length)
        self.signal_ema = SourceEma(signal_smoothing)

    def update(self, close: float) -> tuple[float, float]:
        """Return ``(macd_line, signal_line)`` for the current close."""
        macd_line = self.fast_ema.update(close) - self.slow_ema.update(close)
        signal_line = self.signal_ema.update(macd_line)
        return macd_line, signal_line

    def reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()


def crossover(current: float, reference: float, previous: float, previous_reference: float) -> bool:
    """Return whether the source crossed strictly above its reference."""
    return current > reference and previous <= previous_reference


def crossunder(current: float, reference: float, previous: float, previous_reference: float) -> bool:
    """Return whether the source crossed strictly below its reference."""
    return current < reference and previous >= previous_reference


def source_signals(
    *,
    macd_line: float,
    signal_line: float,
    previous_macd_line: float,
    previous_signal_line: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool]:
    """Return ``(buy_signal, sell_signal)`` using the FMZ bar-close rules."""
    buy_signal = crossover(
        macd_line,
        signal_line,
        previous_macd_line,
        previous_signal_line,
    ) and rsi < rsi_overbought
    sell_signal = crossunder(
        macd_line,
        signal_line,
        previous_macd_line,
        previous_signal_line,
    ) and rsi > rsi_oversold
    return buy_signal, sell_signal


class MacdRsiDynamicCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ 473935 defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0025


class MacdRsiDynamicCrossoverStrategy(Strategy):
    """Enter long on confirmed MACD crosses and close on opposite crosses.

    Strategy Refactor V3: the long entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit quantity). The bearish-cross exit closes reduce-only. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar low breaches that distance below
    the actual average entry (also after a restart); a net long without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MacdRsiDynamicCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.macd = SourceMacd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
        )
        self.rsi = RelativeStrengthIndex(
            config.rsi_length,
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_macd_line: float | None = None
        self._previous_signal_line: float | None = None
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=bar.ts_event >= self.config.trade_start_ns)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        if buy_signal and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_signal and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        macd_line, signal_line = self.macd.update(close)
        self.rsi.update_raw(close)
        previous_macd_line = self._previous_macd_line
        previous_signal_line = self._previous_signal_line
        self._previous_macd_line = macd_line
        self._previous_signal_line = signal_line
        if (
            not trade
            or not self.rsi.initialized
            or previous_macd_line is None
            or previous_signal_line is None
        ):
            return None
        return source_signals(
            macd_line=macd_line,
            signal_line=signal_line,
            previous_macd_line=previous_macd_line,
            previous_signal_line=previous_signal_line,
            rsi=self.rsi.value * 100.0,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.rsi.reset()
        self._previous_macd_line = None
        self._previous_signal_line = None
        self._exit_pending = False
