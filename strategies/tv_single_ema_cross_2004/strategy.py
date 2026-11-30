from __future__ import annotations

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


STRATEGY_SLUG = "ema-cross-strategy-custom-conditions"


class TvSingleEmaCross2004Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the source strategy's hourly EMA inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 1
    slow_ema_buy_period: PositiveInt = 20
    slow_ema_sell_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00084


class TvSingleEmaCross2004(Strategy):
    """Enter long on the buy EMA cross and close it on the sell EMA cross.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and only from a flat account with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed 1-hour bar low breaches the percentage below the actual average entry price
    (read from the cache every bar, so it survives a restart), then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (former fixed 1 HYPE mapped
    to order_fraction at the benchmark-window median close), stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: TvSingleEmaCross2004Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema_buy = ExponentialMovingAverage(config.slow_ema_buy_period)
        self.slow_ema_sell = ExponentialMovingAverage(config.slow_ema_sell_period)
        self._previous_buy_pair: tuple[float, float] | None = None
        self._previous_sell_pair: tuple[float, float] | None = None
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
            self._update_signals(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update_signals(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), bar.high.as_double(), is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending_orders():
            return
        buy_signal, sell_signal = signals

        # The source submits the close after the entry, so a simultaneous sell wins.
        if sell_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short:
                self._enter(bar.close.as_double(), OrderSide.SELL)
            return
        if buy_signal:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                self._enter(bar.close.as_double(), OrderSide.BUY)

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

    def _stop_hit(self, low: float, high: float, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return (low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))) if is_long else (high * 100.0 >= entry * (100.0 + float(self.config.stop_loss_pct)))

    def _update_signals(self, close: float) -> tuple[bool, bool] | None:
        """Update all EMAs and return the source-equivalent buy and sell crosses."""
        self.fast_ema.update_raw(close)
        self.slow_ema_buy.update_raw(close)
        self.slow_ema_sell.update_raw(close)
        if not (
            self.fast_ema.initialized
            and self.slow_ema_buy.initialized
            and self.slow_ema_sell.initialized
        ):
            return None

        current_buy_pair = (self.slow_ema_buy.value, self.fast_ema.value)
        current_sell_pair = (self.slow_ema_sell.value, self.fast_ema.value)
        buy_signal = False
        sell_signal = False
        if self._previous_buy_pair is not None:
            previous_slow, previous_fast = self._previous_buy_pair
            buy_signal = (
                current_buy_pair[0] < current_buy_pair[1]
                and previous_slow >= previous_fast
            )
        if self._previous_sell_pair is not None:
            previous_slow, previous_fast = self._previous_sell_pair
            sell_signal = (
                current_sell_pair[0] > current_sell_pair[1]
                and previous_slow <= previous_fast
            )
        self._previous_buy_pair = current_buy_pair
        self._previous_sell_pair = current_sell_pair
        return buy_signal, sell_signal

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float, side: OrderSide) -> None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema_buy.reset()
        self.slow_ema_sell.reset()
        self._previous_buy_pair = None
        self._previous_sell_pair = None
        self._exit_pending = False
