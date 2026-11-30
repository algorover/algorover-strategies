from __future__ import annotations

from datetime import timedelta
from enum import IntEnum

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-retrace-trailing-stop-flip"


class _State(IntEnum):
    WAIT_IDLE = 0
    WAIT_BUY = 1
    WAIT_SELL = 2


class EmaRetraceTrailingStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 7
    ema_slow: PositiveInt = 30
    ratio_down: PositiveFloat = 0.8
    ratio_up: PositiveFloat = 0.8
    up_weighting_pct: PositiveFloat = 50.0
    down_weighting_pct: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 0.8
    stop_profit_threshold: PositiveFloat = 0.9
    enable_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRetraceTrailingStopFlip(Strategy):
    """EMA trend bias with retracement entry and trailing profit exit.

    FMZ index 5425 (趋势跟踪震荡策略.md). Executable FMZ JS: fast EMA above slow
    arms long retracement entries; symmetric short when enabled. Entry after swing
    drawdown exceeds ``ratio_down`` and bounce exceeds weighted fraction; exit on
    ``stop_loss_pct`` or profit giveback via ``stop_profit_threshold``. Bar-close
    port on ``1-HOUR-LAST-EXTERNAL`` (source uses exchange records + ticker poll).

    Changelog 2026-08-21: initial port.
    Changelog 2026-08-21: review — reset swing anchors on entry.

    Managed runtime contract: one netting position; an exit returns the state
    machine to idle, so a new side can only open on a later bar while flat with
    no working orders. Openings are sized by the shared capital-fraction
    decision against the Runtime exposure snapshot; a rejected opening returns
    the state machine to idle. The existing ``stop_loss_pct`` and profit
    giveback exits are kept; any exit cancels orders and latches reduce-only
    closes until actually flat. An actual position the state machine does not
    know (e.g. after a restart) is adopted with the actual average fill as the
    entry reference, or closed via the latch when no average fill is usable.
    """

    def __init__(self, config: EmaRetraceTrailingStopFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._state = _State.WAIT_IDLE
        self._going_short = False
        self._last_high = 0.0
        self._last_low = 0.0
        self._entry_price = 0.0
        self._in_position = False
        self._prev_bar_time: int | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending():
            return
        self._adopt_actual_position()
        if self._exit_pending:
            self._run_exit_latch()
            return
        action = self._advance(bar, trade=True)
        if action is None:
            return
        if action == OrderSide.BUY:
            if self._going_short and self._in_position:
                self._in_position = False
                self._run_exit_latch()
            elif not self._going_short and not self._in_position:
                self._open(OrderSide.BUY, bar.close.as_double())
        elif action == OrderSide.SELL:
            if not self._going_short and self._in_position:
                self._in_position = False
                self._run_exit_latch()
            elif self._going_short and not self._in_position:
                self._open(OrderSide.SELL, bar.close.as_double())

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._in_position = True
        else:
            # Rejected opening: do not wait for an exit of a position that never existed.
            self._state = _State.WAIT_IDLE

    def _actual_side(self) -> tuple[bool, bool]:
        instrument_id = self.config.instrument_id
        return self.portfolio.is_net_long(instrument_id), self.portfolio.is_net_short(instrument_id)

    def _average_fill(self) -> float | None:
        for position in self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _adopt_actual_position(self) -> None:
        """Rebuild exit state for an actual position the state machine does not track."""
        is_long, is_short = self._actual_side()
        if not (is_long or is_short):
            return
        if self._in_position and self._going_short == is_short:
            return
        average = self._average_fill()
        if average is None:
            self._exit_pending = True
            return
        self._in_position = True
        self._going_short = is_short
        self._entry_price = average
        self._last_high = average
        self._last_low = average
        self._state = _State.WAIT_BUY if is_short else _State.WAIT_SELL

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        is_long, is_short = self._actual_side()
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        is_long, is_short = self._actual_side()
        if self._exit_pending and not (is_long or is_short) and not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        if not self._ema_fast.initialized or not self._ema_slow.initialized:
            return None
        if not trade:
            return None

        old_state = self._state
        if self._state == _State.WAIT_IDLE:
            if self._ema_fast.value > self._ema_slow.value:
                self._going_short = False
                self._state = _State.WAIT_BUY
            elif self.config.enable_short and self._ema_fast.value < self._ema_slow.value:
                self._going_short = True
                self._state = _State.WAIT_SELL
            else:
                return None

        if old_state == _State.WAIT_IDLE and self._state != _State.WAIT_IDLE:
            self._last_high = close
            self._last_low = close

        is_long = self._in_position and not self._going_short
        is_short = self._in_position and self._going_short

        if not self._going_short:
            if self._state == _State.WAIT_BUY and not self._in_position:
                last_down = abs((self._last_high - self._last_low) / self._last_high) * 100.0
                current_up = abs((close - self._last_low) / close) * 100.0
                threshold = float(self.config.ratio_down) * (
                    float(self.config.up_weighting_pct) / 100.0
                )
                if last_down > float(self.config.ratio_down) and current_up > threshold:
                    self._entry_price = close
                    self._last_high = close
                    self._last_low = close
                    self._state = _State.WAIT_SELL
                    return OrderSide.BUY
                self._last_high = max(self._last_high, close)
                self._last_low = min(self._last_low, close)
            elif self._state == _State.WAIT_SELL and is_long:
                ratio_stop_profit = abs((close - self._entry_price) / self._entry_price) * 100.0
                ratio_max_up = abs((self._last_high - self._entry_price) / self._entry_price) * 100.0
                if close < self._entry_price and close * 100.0 <= self._last_high * (
                    100.0 - float(self.config.stop_loss_pct)
                ):
                    self._state = _State.WAIT_IDLE
                    return OrderSide.SELL
                if (
                    close > self._entry_price
                    and close < self._last_high
                    and ratio_stop_profit <= ratio_max_up * float(self.config.stop_profit_threshold)
                ):
                    self._state = _State.WAIT_IDLE
                    return OrderSide.SELL
                self._last_high = max(self._last_high, close)
        else:
            if self._state == _State.WAIT_SELL and not is_long and not is_short:
                last_up = abs((self._last_high - self._last_low) / self._last_high) * 100.0
                current_down = abs((self._last_high - close) / self._last_high) * 100.0
                threshold = float(self.config.ratio_up) * (
                    float(self.config.down_weighting_pct) / 100.0
                )
                if last_up > float(self.config.ratio_up) and current_down > threshold:
                    self._entry_price = close
                    self._last_high = close
                    self._last_low = close
                    self._state = _State.WAIT_BUY
                    return OrderSide.SELL
                self._last_high = max(self._last_high, close)
                self._last_low = min(self._last_low, close)
            elif self._state == _State.WAIT_BUY and is_short:
                ratio_stop_profit = abs((self._entry_price - close) / self._entry_price) * 100.0
                ratio_max_down = abs((self._entry_price - self._last_low) / self._entry_price) * 100.0
                if close > self._entry_price and close * 100.0 >= self._last_low * (
                    100.0 + float(self.config.stop_loss_pct)
                ):
                    self._state = _State.WAIT_IDLE
                    return OrderSide.BUY
                if (
                    close < self._entry_price
                    and close > self._last_low
                    and ratio_stop_profit <= ratio_max_down * float(self.config.stop_profit_threshold)
                ):
                    self._state = _State.WAIT_IDLE
                    return OrderSide.BUY
                self._last_high = max(self._last_high, close)
                self._last_low = min(self._last_low, close)

        return None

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

    def _qty(self, price: float) -> Quantity | None:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state = _State.WAIT_IDLE
        self._going_short = False
        self._last_high = 0.0
        self._last_low = 0.0
        self._entry_price = 0.0
        self._in_position = False
        self._prev_bar_time = None
        self._exit_pending = False
