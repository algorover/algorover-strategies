from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-stack-cross-tick-bracket-long"


class SmaStackCrossTickBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_short_period: PositiveInt = 9
    ma_medium_period: PositiveInt = 21
    ma_long_period: PositiveInt = 200
    stop_gain_ticks: PositiveInt = 100
    stop_loss_ticks: PositiveInt = 100
    session_close_hour: PositiveInt = 17
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaStackCrossTickBracketLong(Strategy):
    """SMA stack filter with short-MA crossover and tick brackets (long only).

    FMZ index 3264 (Multi-Moving-Average-Trend-Trading-Strategy.md).
    Pine: ``close > ma_long`` and ``close > ma_medium`` and ``ta.crossover(close,
    ma_short)`` opens long when flat; ``strategy.exit`` uses fixed tick offsets from
    ``entry_price``; ``strategy.close_all`` at 17:00. Source ``period: 3h`` is
    unsupported on Binance futures → ``1-HOUR-LAST-EXTERNAL``. Tick offsets use
    ``instrument.price_increment``.

    Strategy Refactor V3 (2026-09-26): the single long opening goes only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot (the
    preset account-balance ``notional_fraction`` 0.3 maps to ``leverage x
    order_fraction``). The source tick stop/take-profit is anchored to the actual
    average fill (not the signal close), so it survives a restart; a hit on a completed
    bar latches (cancel orders, keep closing reduce-only) until flat with nothing
    pending. The session close remains a reduce-only close.
    """

    def __init__(self, config: SmaStackCrossTickBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.stop_loss_ticks < 1 or config.stop_gain_ticks < 1:
            raise ValueError("stop_loss_ticks and stop_gain_ticks must be >= 1")
        if not 0 <= config.session_close_hour <= 23:
            raise ValueError("session_close_hour must be between 0 and 23")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._ma_short = SimpleMovingAverage(int(config.ma_short_period))
        self._ma_medium = SimpleMovingAverage(int(config.ma_medium_period))
        self._ma_long = SimpleMovingAverage(int(config.ma_long_period))
        self._prev_close: float | None = None
        self._prev_ma_short: float | None = None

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
            self._advance(data, manage=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None:
            return
        if in_position:
            if is_long and signals["exit_long"]:
                self.close_all_positions(iid, reduce_only=True)
            return
        if not signals["long"] or self._has_pending():
            return
        self._enter(OrderSide.BUY, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        buy_sig = self._advance(bar, manage=True)
        return {"long": buy_sig, "short": False, "exit_long": self._is_session_close(bar),
                "exit_short": False}

    def _advance(self, bar: Bar, *, manage: bool) -> bool:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_short = self._prev_ma_short
        self._ma_short.update_raw(close)
        self._ma_medium.update_raw(close)
        self._ma_long.update_raw(close)
        buy_sig = False
        if (
            manage
            and self._ma_short.initialized
            and self._ma_medium.initialized
            and self._ma_long.initialized
            and prev_close is not None
            and prev_short is not None
        ):
            short_val = float(self._ma_short.value)
            medium_val = float(self._ma_medium.value)
            long_val = float(self._ma_long.value)
            cross_up = prev_close <= prev_short and close > short_val
            buy_sig = (
                close > long_val
                and close > medium_val
                and cross_up
            )
            self._prev_ma_short = short_val
        elif self._ma_short.initialized:
            self._prev_ma_short = float(self._ma_short.value)
        self._prev_close = close
        return buy_sig

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source tick stop/take-profit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if not is_long:
            # Long-only strategy: any net short is closed.
            return True
        tick = float(self.instrument.price_increment)
        loss = int(self.config.stop_loss_ticks) * tick
        gain = int(self.config.stop_gain_ticks) * tick
        return bar.low.as_double() <= entry - loss or bar.high.as_double() >= entry + gain

    def _is_session_close(self, bar: Bar) -> bool:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.hour == int(self.config.session_close_hour) and ts.minute == 0

    def _entry_price(self) -> float | None:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ma_short.reset()
        self._ma_medium.reset()
        self._ma_long.reset()
        self._prev_close = None
        self._prev_ma_short = None
        self._exit_pending = False
