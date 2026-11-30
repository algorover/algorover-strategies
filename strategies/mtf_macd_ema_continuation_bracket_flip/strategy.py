from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-macd-ema-continuation-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfMacdEmaContinuationBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "3-MINUTE-LAST-EXTERNAL"
    ema_length: PositiveInt = 200
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    break_even_trigger_pct: PositiveFloat = 0.0005
    initial_stop_pct: PositiveFloat = 0.001
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfMacdEmaContinuationBracketFlip(Strategy):
    """5m MACD continuation with 3m MACD and EMA200 trend filter.

    FMZ index 4013 (Multi-Timeframe-MACD-Crossover-Continuation-Strategy-with-EMA-Trend-Filter.md).
    Long when MACD crosses above signal above zero with 3m MACD bullish, prior bullish
    cross flag set, and close above EMA200; short mirrored below zero. Break-even ratchet
    after ``break_even_trigger_pct`` favorable move; initial ``initial_stop_pct`` stop.
    NY session filters omitted (crypto 24/7). Source ``period: 5m`` with native 3m HTF feed.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    initial stop is armed only for an approved entry; stop exits latch: cancel open
    orders and keep closing reduce-only until actually flat. After a restart without
    stop state the stop is rebuilt from the average entry.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart stop rebuild and exit latch.
    """

    def __init__(self, config: MtfMacdEmaContinuationBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < float(config.initial_stop_pct) < 1.0:
            raise ValueError("initial_stop_pct must be in (0, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._htf_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._htf_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._htf_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._htf_macd: float | None = None
        self._htf_sig: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._bullish_crossed = False
        self._bearish_crossed = False
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._breakeven_armed = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance_signal(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._reset_position_state()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(
            close, high, low, is_long,
        )
        if self._exit_pending or exit_hit:
            self._reset_position_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        if signals["long"] and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signals["short"] and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _arm_position(self, entry: float, *, is_long: bool) -> None:
        sl_pct = float(self.config.initial_stop_pct)
        self._entry_price = entry
        self._stop_price = entry * (1.0 - sl_pct) if is_long else entry * (1.0 + sl_pct)
        self._breakeven_armed = False

    def _stop_hit(self, close: float, high: float, low: float, is_long: bool) -> bool:
        """Initial stop with break-even ratchet; rebuilt from the average entry after a restart."""
        if self._entry_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._arm_position(avg, is_long=is_long)
        trigger_pct = float(self.config.break_even_trigger_pct)
        if is_long:
            if not self._breakeven_armed and close >= self._entry_price * (1.0 + trigger_pct):
                self._breakeven_armed = True
                self._stop_price = self._entry_price
            return self._stop_price > 0.0 and low <= self._stop_price
        if not self._breakeven_armed and close <= self._entry_price * (1.0 - trigger_pct):
            self._breakeven_armed = True
            self._stop_price = self._entry_price
        return self._stop_price > 0.0 and high >= self._stop_price

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_fast.update_raw(close)
        self._htf_slow.update_raw(close)
        if not self._htf_fast.initialized or not self._htf_slow.initialized:
            return
        macd = float(self._htf_fast.value) - float(self._htf_slow.value)
        self._htf_signal.update_raw(macd)
        if self._htf_signal.initialized:
            self._htf_macd = macd
            self._htf_sig = float(self._htf_signal.value)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not all(x.initialized for x in (self._ema, self._macd_fast, self._macd_slow)):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)

        if trade and prev_macd is not None and prev_signal is not None:
            if _crossed_over(prev_macd, prev_signal, macd_line, signal_line) and macd_line > 0.0:
                self._bullish_crossed = True
            if _crossed_under(prev_macd, prev_signal, macd_line, signal_line) and macd_line < 0.0:
                self._bearish_crossed = True

        long_sig = short_sig = False
        if (
            trade
            and prev_macd is not None
            and prev_signal is not None
            and self._htf_macd is not None
            and self._htf_sig is not None
        ):
            ema_val = float(self._ema.value)
            long_sig = (
                _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
                and macd_line > 0.0
                and signal_line > 0.0
                and self._htf_macd > self._htf_sig
                and self._bullish_crossed
                and close > ema_val
            )
            short_sig = (
                _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
                and macd_line < 0.0
                and signal_line < 0.0
                and self._htf_macd < self._htf_sig
                and self._bearish_crossed
                and close < ema_val
            )

        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return {"long": False, "short": False}
        return {"long": long_sig, "short": short_sig}

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._breakeven_armed = False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
            self._arm_position(price, is_long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._htf_macd = self._htf_sig = None
        self._prev_macd = self._prev_signal = None
        self._bullish_crossed = self._bearish_crossed = False
        self._reset_position_state()
