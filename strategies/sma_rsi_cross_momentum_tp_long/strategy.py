from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-rsi-cross-momentum-tp-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SmaRsiCrossMomentumTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_short_period: PositiveInt = 20
    sma_long_period: PositiveInt = 30
    rsi_period: PositiveInt = 14
    rsi_overbought: float = 75.0
    rsi_oversold: float = 25.0
    take_profit_pct: PositiveFloat = 2.0
    enable_take_profit: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaRsiCrossMomentumTpLong(Strategy):
    """SMA golden cross with RSI momentum filter and optional take profit.

    FMZ index 4883 (Moving-Average-RSI-Crossover-Momentum-Confirmation-Strategy.md).
    Executable Pine: long on ``crossover(smaShort,smaLong)`` with ``rsi > oversold``;
    close on death cross with ``rsi < overbought`` or optional percent take profit.
    Long-only (no short entries). Nautilus RSI scaled to 0–100 for Pine thresholds.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one long position, no entry while any position or order is
    live. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when
    a completed bar's low breaches the percentage below the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending. After
    a restart an open position resumes its take-profit/signal exits from the actual average
    entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and restart state rebuild.
    """

    def __init__(self, config: SmaRsiCrossMomentumTpLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.sma_short_period >= config.sma_long_period:
            raise ValueError("sma_short_period must be less than sma_long_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_short = SimpleMovingAverage(int(config.sma_short_period))
        self._sma_long = SimpleMovingAverage(int(config.sma_long_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._entry_price = 0.0
        self._in_buy_state = False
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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and not self._in_buy_state:
            self._restore_entry()
        stop_hit = in_position and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()

        if signals["buy"] and not in_position:
            if self._enter(OrderSide.BUY, close):
                self._in_buy_state = True
                self._entry_price = close
            return

        if is_long and self._in_buy_state:
            if self.config.enable_take_profit and self._take_profit_hit(close):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._in_buy_state = False
            elif signals["sell"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._in_buy_state = False

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._sma_short.update_raw(close)
        self._sma_long.update_raw(close)
        self._rsi.update_raw(close)
        if (
            not self._sma_short.initialized
            or not self._sma_long.initialized
            or not self._rsi.initialized
            or prev_short is None
            or prev_long is None
        ):
            if self._sma_short.initialized and self._sma_long.initialized:
                self._prev_short = float(self._sma_short.value)
                self._prev_long = float(self._sma_long.value)
            return None

        short = float(self._sma_short.value)
        long = float(self._sma_long.value)
        rsi = float(self._rsi.value) * 100.0
        buy = sell = False
        if trade:
            buy = (
                _crossed_over(prev_short, prev_long, short, long)
                and rsi > float(self.config.rsi_oversold)
            )
            sell = (
                _crossed_under(prev_short, prev_long, short, long)
                and rsi < float(self.config.rsi_overbought)
            )
        self._prev_short = short
        self._prev_long = long
        return {"buy": buy, "sell": sell}

    def _restore_entry(self) -> None:
        """Resume TP/signal exits from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if positions and float(positions[0].avg_px_open) > 0.0:
            self._entry_price = float(positions[0].avg_px_open)
            self._in_buy_state = True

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
        self._in_buy_state = False
        self._entry_price = 0.0
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        # Scaled by 100 to avoid float misses exactly at the boundary.
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _take_profit_hit(self, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        target = self._entry_price * (1.0 + float(self.config.take_profit_pct) / 100.0)
        return close >= target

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
        self._prev_short = None
        self._prev_long = None
        self._entry_price = 0.0
        self._in_buy_state = False
        self._exit_pending = False
