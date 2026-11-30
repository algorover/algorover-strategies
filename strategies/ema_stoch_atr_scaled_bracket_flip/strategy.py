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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-stoch-atr-scaled-bracket-flip"

class EmaStochAtrScaledBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 50
    stoch_period: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    stoch_oversold: PositiveFloat = 30.0
    stoch_overbought: PositiveFloat = 70.0
    atr_period: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 2.0
    second_take_profit_atr_mult: PositiveFloat = 3.0
    breakeven_path_fraction: PositiveFloat = 0.5
    first_take_profit_fraction: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class EmaStochAtrScaledBracketFlip(Strategy):
    """EMA trend filter with stochastic extremes and scaled ATR brackets.

    FMZ index 3814 (Multi-Timeframe-Trend-Following-with-Stochastic-Oscillator-Strategy.md).
    Executable Pine: long when ``stochK < 30`` and ``close > ema50``; short when ``stochK > 70``
    and ``close < ema50``; ATR(14) stop at 1.5× and staged limits at 2× and 3× ATR with
    breakeven after half the first-target path. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. A full bracket exit (ATR/breakeven stop or final target) cancels open
    orders and latches reduce-only closing until actually flat. An open position without
    recorded bracket state (e.g. after a restart) has its brackets rebuilt from the actual
    ``avg_px_open`` and current ATR, or is closed through the latch when that is unavailable.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch and restart bracket rebuild.
    """

    def __init__(self, config: EmaStochAtrScaledBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        if not 0.0 < config.first_take_profit_fraction <= 1.0:
            raise ValueError("first_take_profit_fraction must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._stoch = Stochastics(
            int(config.stoch_period),
            int(config.stoch_smooth_d),
            int(config.stoch_smooth_k),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._second_take_profit_price = 0.0
        self._breakeven_armed = False
        self._first_partial_done = False
        self._position_side: int = 0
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = self._in_position()
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if in_position and self._manage_open(high=high, low=low, close=close):
            # Full bracket exit latched: keep indicators current, no entry on this path.
            self._advance(bar, trade=True)
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._clear_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _in_position(self) -> bool:
        return bool(
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _ensure_brackets(self) -> bool:
        """Rebuild missing/mismatched bracket state from the actual fill; False if impossible."""
        side = 1 if self.portfolio.is_net_long(self.config.instrument_id) else -1
        if self._position_side == side and self._stop_price > 0.0:
            return True
        entry = self._average_entry()
        if entry is None or entry <= 0.0 or not self._atr.initialized:
            return False
        self._seed_brackets(OrderSide.BUY if side > 0 else OrderSide.SELL, entry)
        return True

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._stoch.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._atr.handle_bar(bar)

        if (
            not trade
            or not self._ema.initialized
            or not self._stoch.initialized
            or not self._atr.initialized
        ):
            return None

        k = self._stoch.value_k
        ema = float(self._ema.value)
        long_sig = k < float(self.config.stoch_oversold) and close > ema
        short_sig = k > float(self.config.stoch_overbought) and close < ema
        return {"long": long_sig, "short": short_sig}

    def _manage_open(self, *, high: float, low: float, close: float) -> bool:
        """Apply the brackets; returns True when a full exit was latched."""
        if not self._ensure_brackets():
            self._clear_brackets()
            self._latch_exit(True)
            return True
        entry = self._average_entry() or self._entry_price
        if entry <= 0.0:
            self._clear_brackets()
            self._latch_exit(True)
            return True

        if self._position_side > 0:
            path = self._take_profit_price - entry
            if (
                not self._breakeven_armed
                and path > 0.0
                and close >= entry + path * float(self.config.breakeven_path_fraction)
            ):
                self._stop_price = entry
                self._breakeven_armed = True

            if not self._first_partial_done and high >= self._take_profit_price:
                self._partial_close()
                self._first_partial_done = True
                if not self.portfolio.is_net_long(self.config.instrument_id):
                    self._clear_brackets()
                    return False

            if high >= self._second_take_profit_price or low <= self._stop_price:
                self._clear_brackets()
                self._latch_exit(True)
                return True
        elif self._position_side < 0:
            path = entry - self._take_profit_price
            if (
                not self._breakeven_armed
                and path > 0.0
                and close <= entry - path * float(self.config.breakeven_path_fraction)
            ):
                self._stop_price = entry
                self._breakeven_armed = True

            if not self._first_partial_done and low <= self._take_profit_price:
                self._partial_close()
                self._first_partial_done = True
                if not self.portfolio.is_net_short(self.config.instrument_id):
                    self._clear_brackets()
                    return False

            if low <= self._second_take_profit_price or high >= self._stop_price:
                self._clear_brackets()
                self._latch_exit(True)
                return True
        return False

    def _seed_brackets(self, side: OrderSide, entry: float) -> None:
        atr = float(self._atr.value)
        stop_mult = float(self.config.stop_atr_mult)
        tp_mult = float(self.config.take_profit_atr_mult)
        tp2_mult = float(self.config.second_take_profit_atr_mult)
        if side == OrderSide.BUY:
            self._stop_price = entry - stop_mult * atr
            self._take_profit_price = entry + tp_mult * atr
            self._second_take_profit_price = entry + tp2_mult * atr
            self._position_side = 1
        else:
            self._stop_price = entry + stop_mult * atr
            self._take_profit_price = entry - tp_mult * atr
            self._second_take_profit_price = entry - tp2_mult * atr
            self._position_side = -1
        self._entry_price = entry
        self._breakeven_armed = False
        self._first_partial_done = False

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._second_take_profit_price = 0.0
        self._breakeven_armed = False
        self._first_partial_done = False
        self._position_side = 0

    def _partial_close(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        qty = positions[0].quantity
        fraction = float(self.config.first_take_profit_fraction)
        partial = self.instrument.make_qty(qty.as_double() * fraction, round_down=True)
        if partial.as_double() <= 0.0:
            return
        side = OrderSide.SELL if positions[0].is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=partial,
                reduce_only=True,
            )
        )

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
            )
        )
        self._seed_brackets(side, price)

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
        self._ema.reset()
        self._stoch.reset()
        self._atr.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
