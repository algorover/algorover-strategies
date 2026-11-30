from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma21-50-200-engulfing-rsi-bracket-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.001 <= config.stop_loss_pct < 1.0:
        raise ValueError("stop_loss_pct (fraction) must be at least 0.001 and below 1")
    if not config.take_profit_pct < 1.0:
        raise ValueError("take_profit_pct (fraction) must be below 1")


class Sma21_50_200EngulfingRsiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast_length: PositiveInt = 21
    ma_mid_length: PositiveInt = 50
    ma_slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 0.70
    rsi_oversold: PositiveFloat = 0.30
    take_profit_pct: PositiveFloat = 0.04
    stop_loss_pct: PositiveFloat = 0.01
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class Sma21_50_200EngulfingRsiBracketFlip(Strategy):
    """SMA21/200 cross plus engulfing and RSI filter with percent brackets.

    FMZ index 5797 (黄金复合移动平均线交叉RSI混入策略Gold-Trading-with-Simons-Strategy.md).
    Executable Pine: ``crossover(ma21, ma200)`` / ``crossunder`` with close vs ma21/ma50,
    Nautilus RSI 0–1 thresholds, engulfing confirmation; 4% TP / 1% SL brackets.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    2026-08-21 review: always run ``_advance`` before pending gate; pending only blocks entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The source 1% stop / 4% target (close vs the
    entry-fixed anchor) cancels open orders and closes reduce-only through a persistent
    latch until flat with nothing pending. After a restart the anchor is rebuilt from
    ``avg_px_open``; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket anchor restore and exit latch.
    """

    def __init__(self, config: Sma21_50_200EngulfingRsiBracketFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma21 = SimpleMovingAverage(int(config.ma_fast_length))
        self._ma50 = SimpleMovingAverage(int(config.ma_mid_length))
        self._ma200 = SimpleMovingAverage(int(config.ma_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_ma21: float | None = None
        self._prev_ma200: float | None = None
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._entry_price = 0.0
        self._entry_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        record_missing = in_position and not self._restore_entry(is_long=is_long)
        enter_long, enter_short, exit_long, exit_short = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        risk_exit = record_missing or (exit_long and is_long) or (exit_short and is_short)
        if risk_exit:
            self._entry_price = 0.0
            self._entry_side = None
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return
        close = bar.close.as_double()
        if enter_long and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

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

        Returns True while the exit is still in progress; no entry runs on that path.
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
        return False

    def _open(self, side: OrderSide, close: float) -> None:
        self._entry_price = close
        self._entry_side = side
        self._enter(side, close)

    def _restore_entry(self, *, is_long: bool) -> bool:
        """Rebuild missing bracket anchor from avg_px_open after a restart.

        Returns False when no strategy position record exists (exit instead of holding
        an unprotected position).
        """
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._entry_price > 0.0 and self._entry_side == side:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._entry_price = float(positions[0].avg_px_open)
        self._entry_side = side
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close
        prev_ma21 = self._prev_ma21
        prev_ma200 = self._prev_ma200

        self._ma21.update_raw(close)
        self._ma50.update_raw(close)
        self._ma200.update_raw(close)
        self._rsi.update_raw(close)

        enter_long = enter_short = exit_long = exit_short = False

        if (
            trade
            and self._ma21.initialized
            and self._ma50.initialized
            and self._ma200.initialized
            and self._rsi.initialized
            and prev_ma21 is not None
            and prev_ma200 is not None
            and prev_open is not None
            and prev_close is not None
        ):
            ma21 = float(self._ma21.value)
            ma50 = float(self._ma50.value)
            ma200 = float(self._ma200.value)
            rsi_val = float(self._rsi.value)
            cross_up = prev_ma21 <= prev_ma200 and ma21 > ma200
            cross_dn = prev_ma21 >= prev_ma200 and ma21 < ma200
            bull_engulf = (
                close > open_
                and prev_close < prev_open
                and open_ < prev_close
                and close > prev_open
            )
            bear_engulf = (
                close < open_
                and prev_close > prev_open
                and open_ > prev_close
                and close < prev_open
            )
            enter_long = (
                self.config.allow_long
                and cross_up
                and close > ma21
                and close > ma50
                and rsi_val < float(self.config.rsi_overbought)
                and bull_engulf
            )
            enter_short = (
                self.config.allow_short
                and cross_dn
                and close < ma21
                and close < ma50
                and rsi_val > float(self.config.rsi_oversold)
                and bear_engulf
            )
            if self._entry_price > 0.0 and self._entry_side is not None:
                if self._entry_side == OrderSide.BUY:
                    stop = self._entry_price * (1.0 - float(self.config.stop_loss_pct))
                    target = self._entry_price * (1.0 + float(self.config.take_profit_pct))
                    exit_long = close <= stop or close >= target
                else:
                    stop = self._entry_price * (1.0 + float(self.config.stop_loss_pct))
                    target = self._entry_price * (1.0 - float(self.config.take_profit_pct))
                    exit_short = close >= stop or close <= target

        if self._ma21.initialized and self._ma200.initialized:
            self._prev_ma21 = float(self._ma21.value)
            self._prev_ma200 = float(self._ma200.value)
        self._prev_open = open_
        self._prev_close = close
        return enter_long, enter_short, exit_long, exit_short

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ma21.reset()
        self._ma50.reset()
        self._ma200.reset()
        self._rsi.reset()
        self._prev_ma21 = None
        self._prev_ma200 = None
        self._prev_open = None
        self._prev_close = None
        self._entry_price = 0.0
        self._entry_side = None
