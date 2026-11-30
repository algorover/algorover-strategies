from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quarterly-ema-rsi-pullback-long"


class QuarterlyEmaRsiPullbackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 10
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_entry_max: PositiveFloat = 40.0
    profit_ema_mult: PositiveFloat = 1.08
    stop_loss_pct: PositiveFloat = 0.15
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuarterlyEmaRsiPullbackLong(Strategy):
    """EMA pullback long with RSI filter, profit cap, and percent stop.

    FMZ index 4372 (季度EMA动态回撤交易系统-Quarterly-EMA-Pullback-Trading-System.md).
    Long when ``crossover(close, ema10) or crossover(close, ema21)`` and ``rsi < 40``;
    exit when ``close > ema10 * 1.08`` or ``crossunder(close, ema10)``; stop at
    ``entryPrice * 0.85``. Narrative describes 10/21-day EMA quarterly swing trading;
    Pine header ``period: 1m`` is a short demo — remapped to ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-19: Pine bar order entry → exit → stop; refresh ``entryPrice`` on
    repeat entry signals while long.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source percent stop (``stop_loss_pct`` as a
    fraction of the signal close) is kept; a long position without stop state (e.g. after a
    restart) rebuilds it from the actual average entry, and a net position without a strategy
    position record is closed. The stop exit latches until flat with nothing pending.
    """

    def __init__(self, config: QuarterlyEmaRsiPullbackLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction in [0.001, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema10 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema21 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_ema10: float | None = None
        self._prev_ema21: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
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
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        # Pine bar order: entry (refreshing entryPrice/stop) -> exit -> stop.
        if (
            signals is not None
            and signals["enter"]
            and not self._exit_pending
            and not self._has_pending()
        ):
            if not is_long:
                self._enter(OrderSide.BUY, close)
            self._entry_price = close
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))

        if self._exit_pending or (is_long and self._stop_hit(low)):
            self._latch_exit(is_long)
            return

        if signals is None or self._has_pending() or not is_long:
            return
        if signals["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()

    def _stop_hit(self, low: float) -> bool:
        """Source stop; missing stop state is rebuilt from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._entry_price = entry
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
        return low <= self._stop_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ema10 = self._prev_ema10
        prev_ema21 = self._prev_ema21

        self._ema10.update_raw(close)
        self._ema21.update_raw(close)
        self._rsi.update_raw(close)
        if not (self._ema10.initialized and self._ema21.initialized and self._rsi.initialized):
            return None

        ema10 = float(self._ema10.value)
        ema21 = float(self._ema21.value)
        rsi = float(self._rsi.value)

        enter = False
        exit_sig = False
        if trade and prev_close is not None and prev_ema10 is not None and prev_ema21 is not None:
            cross10 = prev_close <= prev_ema10 and close > ema10
            cross21 = prev_close <= prev_ema21 and close > ema21
            cross_below10 = prev_close >= prev_ema10 and close < ema10
            enter = (cross10 or cross21) and rsi < float(self.config.rsi_entry_max)
            exit_sig = close > ema10 * float(self.config.profit_ema_mult) or cross_below10

        self._prev_close = close
        self._prev_ema10 = ema10
        self._prev_ema21 = ema21

        if not trade:
            return None
        return {"enter": enter, "exit": exit_sig}

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0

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
        self._ema10.reset()
        self._ema21.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_ema10 = None
        self._prev_ema21 = None
        self._clear_brackets()
        self._exit_pending = False
