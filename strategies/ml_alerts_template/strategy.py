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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ml-alerts-template"


class _SimpleMovingAverage:
    """Maintain a fixed-window arithmetic mean with Pine-compatible readiness."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _WilderMovingAverage:
    """Calculate Pine ta.rma using an SMA seed followed by Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if not self.initialized:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
                self.initialized = True
            return
        self.value = ((self.period - 1) * self.value + value) / self.period

    def reset(self) -> None:
        self.seed.clear()
        self.value = 0.0
        self.initialized = False


class _SourceIndicators:
    """Calculate the EMA, ATR, and histogram series used by the FMZ source."""

    def __init__(
        self,
        ema_length: int,
        reference_ema_length: int,
        atr_length: int,
        hist_fast_length: int,
        hist_slow_length: int,
        hist_signal_length: int,
    ) -> None:
        self.ema = ExponentialMovingAverage(ema_length)
        self.reference_ema = ExponentialMovingAverage(reference_ema_length)
        self.atr_basis = ExponentialMovingAverage(atr_length)
        self.atr = _WilderMovingAverage(atr_length)
        self.hist_fast = ExponentialMovingAverage(hist_fast_length)
        self.hist_slow = ExponentialMovingAverage(hist_slow_length)
        self.hist_signal = _SimpleMovingAverage(hist_signal_length)
        self.previous_close: float | None = None
        self.histogram = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.ema.initialized
            and self.atr_basis.initialized
            and self.atr.initialized
            and self.hist_fast.initialized
            and self.hist_slow.initialized
            and self.hist_signal.initialized
        )

    def update(self, high: float, low: float, close: float) -> None:
        previous_close = self.previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        self.ema.update_raw(close)
        self.reference_ema.update_raw(close)
        self.atr_basis.update_raw(close)
        self.atr.update_raw(true_range)
        self.hist_fast.update_raw(close)
        self.hist_slow.update_raw(close)
        if self.hist_fast.initialized and self.hist_slow.initialized:
            macd = self.hist_fast.value - self.hist_slow.value
            self.hist_signal.update_raw(macd)
            if self.hist_signal.initialized:
                self.histogram = macd - self.hist_signal.value
        self.previous_close = close

    def reset(self) -> None:
        self.ema.reset()
        self.reference_ema.reset()
        self.atr_basis.reset()
        self.atr.reset()
        self.hist_fast.reset()
        self.hist_slow.reset()
        self.hist_signal.reset()
        self.previous_close = None
        self.histogram = 0.0


def source_signals(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    ema: float,
    previous_ema: float,
    atr_basis: float,
    atr: float,
    histogram: float,
    previous_histogram: float,
    trade_exit_signals: bool,
) -> tuple[bool, bool, bool, bool]:
    """Return long, long-exit, short, and short-exit signals in source order."""
    ema_plus_atr = atr_basis + atr
    ema_minus_atr = atr_basis - atr
    trade_up = ema > previous_ema and low > ema_minus_atr and histogram > previous_histogram
    trade_exit = trade_exit_signals and ema < previous_ema and not trade_up
    trade_down = (
        (ema < previous_ema and histogram < previous_histogram)
        or (
            high > ema_plus_atr
            and close < ema_plus_atr
            and close < open_price
            and histogram < previous_histogram
        )
    ) and not trade_up
    exit_short = (
        low < ema_minus_atr
        and close > open_price
        and ema > previous_ema
        and histogram > previous_histogram
    )
    return trade_up, trade_exit, trade_down, exit_short


class TradeLineState:
    """Preserve the persistent Pine state and return the new target direction."""

    def __init__(self) -> None:
        self.previous_short = 0
        self.previous_long = 0
        self.previous_exit = 0
        self.previous_short_exit = 0
        self.value = 0

    def update(
        self,
        *,
        trade_up: bool,
        trade_exit: bool,
        trade_down: bool,
        exit_short: bool,
        trade_shorts: bool,
        trade_exit_signals: bool,
    ) -> int:
        """Return 1000 for long, -1000 for short, or 0 for flat."""
        in_short = self.previous_short == 1
        in_long = self.previous_long == 1
        in_exit = self.previous_exit == 1
        in_short_exit = self.previous_short_exit == 1

        short_filter = trade_down and trade_shorts and not trade_up
        if short_filter:
            self.previous_short = 1
        elif trade_up:
            self.previous_short = -1

        long_filter = trade_up and not (trade_down or trade_exit)
        if long_filter:
            self.previous_long = 1
        elif trade_down:
            self.previous_long = -1

        exit_filter = trade_exit_signals and trade_exit and not trade_down and not trade_up
        if exit_filter:
            self.previous_exit = 1
        elif trade_down or trade_up:
            self.previous_exit = -1

        short_exit_filter = exit_short and (in_short or trade_down) and not trade_up
        if short_exit_filter:
            self.previous_short_exit = 1
        elif trade_down or trade_up:
            self.previous_short_exit = -1

        down_color = (trade_down and not trade_up) or (trade_down and not trade_exit)
        up_color = trade_up or (
            (trade_up or in_long)
            and not (trade_exit or trade_down or (in_exit and not trade_up))
        )
        exit_color = trade_exit and not (down_color or trade_up)

        if (up_color and not (trade_down or trade_exit)) or trade_up:
            self.value = 1000
        elif (trade_shorts and trade_down) or (
            not (in_short and (exit_short or in_short_exit))
            and trade_shorts
            and (in_short or down_color)
        ):
            self.value = -1000
        elif not (trade_up or up_color) and (
            (not trade_shorts and exit_color)
            or (in_short and exit_short)
            or (trade_shorts and trade_exit and up_color and not down_color)
            or (trade_shorts and trade_exit and not down_color and not up_color)
        ):
            self.value = 0
        return self.value

    def reset(self) -> None:
        self.previous_short = 0
        self.previous_long = 0
        self.previous_exit = 0
        self.previous_short_exit = 0
        self.value = 0


class MlAlertsTemplateConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the ML Alerts Template migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_shorts: bool = True
    trade_exit_signals: bool = True
    ema_length: PositiveInt = 10
    reference_ema_length: PositiveInt = 200
    atr_length: PositiveInt = 12
    hist_fast_length: PositiveInt = 12
    hist_slow_length: PositiveInt = 26
    hist_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 18
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018


class MlAlertsTemplate(Strategy):
    """Bar-based migration of FMZ strategy 363756.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit order quantity). The trade line closes an opposite position first and opens
    on a later bar only when flat, as in the source. The source has no loss exit, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position
    record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MlAlertsTemplateConfig) -> None:
        super().__init__(config)
        if config.hist_fast_length >= config.hist_slow_length:
            raise ValueError("Histogram fast length must be less than slow length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.indicators = _SourceIndicators(
            config.ema_length,
            config.reference_ema_length,
            config.atr_length,
            config.hist_fast_length,
            config.hist_slow_length,
            config.hist_signal_length,
        )
        self.trade_line = TradeLineState()
        self.previous_ema: float | None = None
        self.previous_histogram: float | None = None
        self._exit_pending = False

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        exiting = self._risk_gate(bar)
        self._process_bar(bar, trade=not exiting)

    def _risk_gate(self, bar: Bar) -> bool:
        """Return True while a risk exit is still in progress (no entries on this path)."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            return self._latch_exit(in_position)
        return False

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.indicators.update(high, low, close)
        if not self.indicators.initialized:
            return

        ema = self.indicators.ema.value
        histogram = self.indicators.histogram
        previous_ema = self.previous_ema
        previous_histogram = self.previous_histogram
        self.previous_ema = ema
        self.previous_histogram = histogram
        if previous_ema is None or previous_histogram is None:
            return

        signals = source_signals(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            ema=ema,
            previous_ema=previous_ema,
            atr_basis=self.indicators.atr_basis.value,
            atr=self.indicators.atr.value,
            histogram=histogram,
            previous_histogram=previous_histogram,
            trade_exit_signals=self.config.trade_exit_signals,
        )
        target = self.trade_line.update(
            trade_up=signals[0],
            trade_exit=signals[1],
            trade_down=signals[2],
            exit_short=signals[3],
            trade_shorts=self.config.trade_shorts,
            trade_exit_signals=self.config.trade_exit_signals,
        )
        if trade:
            self._reconcile_target(target, close)

    def _reconcile_target(self, target: int, price: float) -> None:
        if self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if target > 0:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                self._submit_entry(OrderSide.BUY, price)
        elif target < 0 and self.config.trade_shorts:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short:
                self._submit_entry(OrderSide.SELL, price)
        elif is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.indicators.reset()
        self.trade_line.reset()
        self.previous_ema = None
        self.previous_histogram = None
        self._exit_pending = False
