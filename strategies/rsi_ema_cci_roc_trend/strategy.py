from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ema-cci-roc-trend"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded stop_loss_pct against the average fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class RsiEmaCciRocTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """RSI-EMA direction, close-only CCI, and ROC activity filter."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 19
    rsi_ema_period: PositiveInt = 12
    cci_period: PositiveInt = 13
    roc_period: PositiveInt = 30
    roc_ema_period: PositiveInt = 15
    activity_threshold_pct: PositiveFloat = 3.5
    stop_loss_pct: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiEmaCciRocTrend(Strategy):
    """Port of the FMZ Stochastic/CCI trend strategy's actual Pine source.

    Despite the source title and prose, Pine uses Wilder RSI(19), EMA(12) of
    RSI, CCI calculated from close only, and EMA-smoothed ROC. This port follows
    that code, preserves its sticky last-long/last-short crossover signals and
    reversals, and applies the ``stop_loss_pct`` stop to average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the
    account-balance ``notional_fraction``; reversals close reduce-only first and
    open only once flat; the stop latches reduce-only closes until flat and a
    position without an average entry is closed.
    """

    def __init__(self, config: RsiEmaCciRocTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self.rsi_ema = ExponentialMovingAverage(config.rsi_ema_period)
        self.roc_ema = ExponentialMovingAverage(config.roc_ema_period)
        history = max(config.cci_period, config.roc_period + 1)
        self._closes: deque[float] = deque(maxlen=history)
        self._last_long_bar = 0
        self._last_short_bar = 0
        self._bar_counter = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar)
        side = self._current_side()
        if self._exit_pending:
            if self._latch_exit(side):
                return
            side = 0
        if self._has_pending():
            return
        close = bar.close.as_double()

        if long_signal and self.config.allow_long and side != 1:
            self._reverse_to(OrderSide.BUY, side, close)
            return
        if short_signal and self.config.allow_short and side != -1:
            self._reverse_to(OrderSide.SELL, side, close)
            return

        if side != 0:
            entry = self._average_entry()
            # A position without an average entry (e.g. restart) is closed, not held.
            if entry is None or stop_breached(
                side=side,
                average_entry=entry,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                self._latch_exit(side)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _latch_exit(self, side: int) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse_to(self, target: OrderSide, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = None
        self._enter(target, price)

    def on_position_closed(self, event) -> None:
        pending = self._pending_reversal
        self._pending_reversal = None
        if pending is None or self._exit_pending:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._enter(*pending)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        prev_out = self.rsi_ema.value if self.rsi_ema.initialized else None
        prev_long = self._last_long_bar
        prev_short = self._last_short_bar
        self._update(bar)
        out = self.rsi_ema.value if self.rsi_ema.initialized else None
        cci = self._cci()
        if (
            prev_out is None
            or out is None
            or cci is None
            or not self.roc_ema.initialized
        ):
            return False, False
        moving = abs(self.roc_ema.value) > float(self.config.activity_threshold_pct)
        long_condition = out > prev_out and moving and cci > 0.0
        short_condition = out < prev_out and moving and cci < 0.0
        if long_condition:
            self._last_long_bar = self._bar_counter
        if short_condition:
            self._last_short_bar = self._bar_counter
        long_signal = (
            long_condition
            and prev_long <= prev_short
            and self._last_long_bar > self._last_short_bar
        )
        short_signal = (
            short_condition
            and prev_short <= prev_long
            and self._last_short_bar > self._last_long_bar
        )
        return long_signal, short_signal

    def _update(self, bar: Bar) -> None:
        self._bar_counter += 1
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self.rsi_ema.update_raw(self.rsi.value)
        self._closes.append(close)
        if len(self._closes) > self.config.roc_period:
            old = list(self._closes)[-self.config.roc_period - 1]
            roc = 100.0 * (close - old) / old if old != 0.0 else 0.0
            self.roc_ema.update_raw(roc)

    def _cci(self) -> float | None:
        if len(self._closes) < self.config.cci_period:
            return None
        values = list(self._closes)[-self.config.cci_period :]
        mean = sum(values) / len(values)
        deviation = sum(abs(value - mean) for value in values) / len(values)
        if deviation == 0.0:
            return 0.0
        return (values[-1] - mean) / (0.015 * deviation)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=False,
            )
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.rsi_ema.reset()
        self.roc_ema.reset()
        self._closes.clear()
        self._last_long_bar = self._last_short_bar = self._bar_counter = 0
        self._exit_pending = False
        self._pending_reversal = None
