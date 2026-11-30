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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-regime-leverage-stop-flip"


def leverage_call_price(entry: float, *, long: bool, leverage: float) -> float:
    """Pine leverage margin-call stop from FMZ index 4868."""
    if long:
        factor = (0.8 + 0.2 * (1.0 / leverage)) / leverage
        return entry * (1.0 - factor)
    factor = (0.78 + 0.2 * (1.0 / leverage)) / leverage
    return entry * (1.0 + factor)


class RsiRegimeLeverageStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 70.0
    trailing_stop: PositiveFloat = 999.99
    take_profit: PositiveFloat = 999.99
    stop_loss: PositiveFloat = 999.99
    margin_call_leverage: PositiveFloat = 200.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiRegimeLeverageStopFlip(Strategy):
    """RSI regime flip with trailing, bracket, and leverage margin-call exits.

    FMZ index 4868 (混沌交易规则止损策略Chaotic-Trading-Rules-Stop-Loss-Strategy.md).
    Executable Pine: long when RSI crosses above oversold after a short regime,
    short when RSI crosses below overbought after a long regime; exits via
    trailing stop, fixed TP/SL (defaults disabled at 99999/100), and leverage call.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Nautilus RSI scaled ×100 for
    Pine thresholds. ``notional_fraction`` replaces Pine sizing.

    Changelog:
    - 2026-08-20: trailing exit uses bar high/low per Pine ``long_ts``/``short_ts``;
      stop overwriting trail refs with close on entry.

    Strategy Refactor V3: the Pine ``leverage`` input only prices the margin-call stop and
    is renamed ``margin_call_leverage`` so it cannot be confused with the managed order
    ``leverage``. Every opening order goes through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the port closed and opened in the
    same bar). Any exit, a position whose side does not match the recorded regime or has
    no entry reference (e.g. after a restart), or a net position without a strategy
    position record cancels orders and latches reduce-only closes until actually flat with
    nothing pending; no entry on that path.
    """

    def __init__(self, config: RsiRegimeLeverageStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        for name in ("trailing_stop", "stop_loss"):
            if getattr(config, name) < 0.01:
                raise ValueError(f"{name} must be at least 0.01")
        if config.margin_call_leverage < 1.0:
            raise ValueError("margin_call_leverage must be >= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_rsi: float | None = None
        self._last_long_time = 0
        self._last_short_time = 0
        self._last_long_signal_time = 0
        self._last_short_signal_time = 0
        self._entry_open = 0.0
        self._last_high: float | None = None
        self._last_low: float | None = None
        self._regime: str | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if sig is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(sig, is_long=is_long)
        if risk_hit:
            self._reset_position_state()
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return

        open_price = bar.open.as_double()
        if sig["enter_long"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, open_price)
            else:
                self._enter(OrderSide.BUY, close, open_price=open_price)
        elif sig["enter_short"] and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, open_price)
            else:
                self._enter(OrderSide.SELL, close, open_price=open_price)

    def _risk_exit_hit(self, sig: dict[str, bool], *, is_long: bool) -> bool:
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            if sig["enter_short"]:
                return False  # regime flip handled by the reversal path
            return sig["exit_long"] or not sig["in_long"] or self._entry_open <= 0.0
        if sig["enter_long"]:
            return False
        return sig["exit_short"] or not sig["in_short"] or self._entry_open <= 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_rsi = self._prev_rsi
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None

        rsi = float(self._rsi.value) * 100.0
        self._prev_rsi = rsi
        if prev_rsi is None:
            return None

        oversold = float(self.config.oversold)
        overbought = float(self.config.overbought)
        long_event = prev_rsi <= oversold and rsi > oversold
        short_event = prev_rsi >= overbought and rsi < overbought

        bar_time = int(bar.ts_event)
        prev_long_time = self._last_long_time
        prev_short_time = self._last_short_time
        if long_event:
            self._last_long_time = bar_time
        if short_event:
            self._last_short_time = bar_time

        long_signal = long_event and prev_long_time <= prev_short_time
        short_signal = short_event and prev_short_time <= prev_long_time

        if long_signal:
            self._last_long_signal_time = bar_time
            self._regime = "long"
            self._entry_open = bar.open.as_double()
            self._last_high = high
            self._last_low = None
        elif short_signal:
            self._last_short_signal_time = bar_time
            self._regime = "short"
            self._entry_open = bar.open.as_double()
            self._last_low = low
            self._last_high = None

        in_long = self._last_long_signal_time > self._last_short_signal_time
        in_short = self._last_short_signal_time > self._last_long_signal_time

        if in_long:
            if self._last_high is None or high > self._last_high:
                self._last_high = high
        else:
            self._last_high = None

        if in_short:
            if self._last_low is None or low < self._last_low:
                self._last_low = low
        else:
            self._last_low = None

        if not trade:
            return None

        ts = float(self.config.trailing_stop)
        tp = float(self.config.take_profit)
        sl = float(self.config.stop_loss)
        lev = float(self.config.margin_call_leverage)
        entry = self._entry_open

        exit_long = False
        exit_short = False
        if in_long and entry > 0.0:
            exit_long = (
                (self._last_high is not None and high <= self._last_high - ts)
                or high >= entry + tp
                or low <= entry - sl
                or low <= leverage_call_price(entry, long=True, leverage=lev)
            )
        if in_short and entry > 0.0:
            exit_short = (
                (self._last_low is not None and low >= self._last_low + ts)
                or low <= entry - tp
                or high >= entry + sl
                or high >= leverage_call_price(entry, long=False, leverage=lev)
            )

        return {
            "enter_long": long_signal,
            "enter_short": short_signal,
            "exit_long": exit_long,
            "exit_short": exit_short,
            "in_long": in_long,
            "in_short": in_short,
        }

    def _reset_position_state(self) -> None:
        self._entry_open = 0.0
        self._last_high = None
        self._last_low = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, *, open_price: float) -> None:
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
        self._entry_open = open_price

    def _flip(self, side: OrderSide, price: float, open_price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, open_price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, open_price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, open_price=open_price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._prev_rsi = None
        self._last_long_time = 0
        self._last_short_time = 0
        self._last_long_signal_time = 0
        self._last_short_signal_time = 0
        self._reset_position_state()
        self._regime = None
        self._exit_pending = False
        self._deferred_entry = None
