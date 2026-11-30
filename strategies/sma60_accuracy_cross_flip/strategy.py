from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "sma60-accuracy-cross-flip"


class Sma60AccuracyCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma: PositiveInt = 10
    slow_ma: PositiveInt = 30
    short_sma_60: PositiveInt = 60
    fast_ma_9: PositiveInt = 9
    ema_7: PositiveInt = 7
    ema_1_length: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma60AccuracyCrossFlip(Strategy):
    """SMA60 vs accuracy-line cross flip with SMA9/EMA7 exits.

    FMZ index 3659 (基于量价信号和烛台模式的买卖策略-Buy-Sell-Strategy-Based-on-Volume-Candlestick-Patterns.md).
    Executable Pine: long on ``crossunder(sma60, accuracy)``, short on ``crossover(sma60, accuracy)``;
    ``accuracy`` uses fast EMA only on the bar where close crosses above slow SMA (Pine ternary,
    not latched). Exits on ``crossunder(sma9, ema7)`` / ``crossover(sma9, ema7)`` before entries.
    Fibonacci, volume MA plots, and trend color plots are display-only. Source TF 1d; catalog 1-DAY.

    Review 2026-08-17: fixed latched accuracy mode and prev/current crossover snapshots.

    Strategy Refactor V3 (2026-09-26): opening orders are sized only by the shared
    managed capital-fraction decision against the Runtime exposure snapshot. An
    opposite signal closes the open position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with nothing pending.
    The source has no loss exit, so an added ``stop_loss_pct`` stop from the
    actual average entry bounds the loss.
    A stop hit cancels open orders and latches reduce-only closes until
    actually flat with no working orders; no entry is taken on that path.
    """

    def __init__(self, config: Sma60AccuracyCrossFlipConfig) -> None:
        super().__init__(config)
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
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast_sma = SimpleMovingAverage(int(config.fast_ma))
        self._slow_sma = SimpleMovingAverage(int(config.slow_ma))
        self._sma60 = SimpleMovingAverage(int(config.short_sma_60))
        self._sma9 = SimpleMovingAverage(int(config.fast_ma_9))
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ma))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ma))
        self._ema7 = ExponentialMovingAverage(int(config.ema_7))
        self._prev_close: float | None = None
        self._prev_slow_sma: float | None = None
        self._prev_sma60: float | None = None
        self._prev_accuracy: float | None = None
        self._prev_sma9: float | None = None
        self._prev_ema7: float | None = None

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        exit_long, exit_short, buy_sig, sell_sig = signals
        closing = False
        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
        elif exit_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
        if buy_sig and (closing or not is_long):
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=in_position, closing=closing)
        elif sell_sig and (closing or not is_short):
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=in_position, closing=closing)

    def _ready(self) -> bool:
        return (
            self._fast_sma.initialized
            and self._slow_sma.initialized
            and self._sma60.initialized
            and self._sma9.initialized
            and self._fast_ema.initialized
            and self._slow_ema.initialized
            and self._ema7.initialized
        )

    def _accuracy_value(
        self,
        close: float,
        prev_close: float | None,
        prev_slow: float | None,
    ) -> float:
        slow = float(self._slow_sma.value)
        if (
            prev_close is not None
            and prev_slow is not None
            and crossed_over(prev_close, prev_slow, close, slow)
        ):
            return float(self._fast_ema.value)
        return float(self._slow_ema.value)

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_slow = self._prev_slow_sma
        prior_sma60 = self._prev_sma60
        prior_accuracy = self._prev_accuracy
        prior_sma9 = self._prev_sma9
        prior_ema7 = self._prev_ema7

        self._fast_sma.update_raw(close)
        self._slow_sma.update_raw(close)
        self._sma60.update_raw(close)
        self._sma9.update_raw(close)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._ema7.update_raw(close)

        if not self._ready():
            self._prev_close = close
            self._prev_slow_sma = float(self._slow_sma.value) if self._slow_sma.initialized else None
            return None

        sma60 = float(self._sma60.value)
        accuracy = self._accuracy_value(close, prev_close, prev_slow)
        sma9 = float(self._sma9.value)
        ema7 = float(self._ema7.value)

        exit_long = exit_short = buy_sig = sell_sig = False
        if (
            trade
            and prior_sma60 is not None
            and prior_accuracy is not None
            and prior_sma9 is not None
            and prior_ema7 is not None
        ):
            exit_long = crossed_under(prior_sma9, prior_ema7, sma9, ema7)
            exit_short = crossed_over(prior_sma9, prior_ema7, sma9, ema7)
            buy_sig = crossed_under(prior_sma60, prior_accuracy, sma60, accuracy)
            sell_sig = crossed_over(prior_sma60, prior_accuracy, sma60, accuracy)

        self._prev_close = close
        self._prev_slow_sma = float(self._slow_sma.value)
        self._prev_sma60 = sma60
        self._prev_accuracy = accuracy
        self._prev_sma9 = sma9
        self._prev_ema7 = ema7
        return exit_long, exit_short, buy_sig, sell_sig

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _clear_trade(self) -> None:
        pass

    def _flip_or_enter(
        self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool = False,
    ) -> None:
        if opposite_open:
            # Close the open position first (unless already closing); open only once flat.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._clear_trade()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average entry, checked on a completed bar."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_trade()
        self._fast_sma.reset()
        self._slow_sma.reset()
        self._sma60.reset()
        self._sma9.reset()
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._ema7.reset()
        self._prev_close = None
        self._prev_slow_sma = None
        self._prev_sma60 = None
        self._prev_accuracy = None
        self._prev_sma9 = None
        self._prev_ema7 = None
