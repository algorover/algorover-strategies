from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-mid-breakout-scalp-flip"


class DonchianMidBreakoutScalpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_window: PositiveInt = 13
    slow_window: PositiveInt = 52
    instant_period: PositiveInt = 3
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianMidBreakoutScalpFlip(Strategy):
    """Donchian mid alignment breakout scalper with channel stop exits.

    FMZ index 5800 (黄金快速突破策略Breakout-Scalper-Catching-Trend-Changes-Quickly.md).
    Buy mode when ``instant_ema > fast_mid > slow_mid``; enter long on stop at ``slow_high``.
    Sell mode when ``instant_ema < fast_mid < slow_mid``; enter short on stop at ``slow_low``.
    Exit long at ``max(fast_low, slow_low)`` or when buy mode ends; mirror for shorts.
    Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one position at a time. Buy and sell modes are mutually
    exclusive, so an open opposite position is always closed by its mode-end exit on the
    same bar and the new side can only open on a later bar once flat with nothing pending
    (the source reversal branch was unreachable and is removed). The channel stop
    (``max(fast_low, slow_low)`` / ``min(fast_high, slow_high)``) is the loss exit: it
    cancels open orders and closes reduce-only through a latch that holds (no entries)
    until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and channel-stop exit latch.
    """

    def __init__(self, config: DonchianMidBreakoutScalpFlipConfig) -> None:
        super().__init__(config)
        if config.fast_window >= config.slow_window:
            raise ValueError("fast_window must be less than slow_window")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = int(config.slow_window)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._instant = ExponentialMovingAverage(int(config.instant_period))
        self._exit_pending = False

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

        (
            buy_mode,
            sell_mode,
            slow_high,
            slow_low,
            exit_long,
            exit_short,
            ready,
        ) = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if not ready:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if is_long:
            if low <= exit_long:
                self._latch_exit(True)
                return
            if not buy_mode:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if is_short:
            if high >= exit_short:
                self._latch_exit(True)
                return
            if not sell_mode:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self._has_pending():
            return

        if buy_mode and not is_long and high >= slow_high:
            self._enter(OrderSide.BUY, close)
        elif sell_mode and not is_short and low <= slow_low:
            self._enter(OrderSide.SELL, close)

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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float, float, bool]:
        close = bar.close.as_double()
        fast = int(self.config.fast_window)
        slow = int(self.config.slow_window)
        self._instant.update_raw(close)
        highs = list(self._highs) + [bar.high.as_double()]
        lows = list(self._lows) + [bar.low.as_double()]
        ready = len(highs) >= slow and self._instant.initialized
        buy_mode = sell_mode = False
        slow_high = slow_low = exit_long = exit_short = 0.0
        if ready:
            fast_high = max(highs[-fast:])
            fast_low = min(lows[-fast:])
            slow_high = max(highs[-slow:])
            slow_low = min(lows[-slow:])
            fast_mid = (fast_high + fast_low) / 2.0
            slow_mid = (slow_high + slow_low) / 2.0
            instant = float(self._instant.value)
            if trade:
                buy_mode = instant > fast_mid and fast_mid > slow_mid
                sell_mode = instant < fast_mid and fast_mid < slow_mid
            exit_long = max(fast_low, slow_low)
            exit_short = min(fast_high, slow_high)
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        return buy_mode, sell_mode, slow_high, slow_low, exit_long, exit_short, ready

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._instant.reset()
