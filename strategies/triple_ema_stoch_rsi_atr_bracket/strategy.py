from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-stoch-rsi-atr-bracket"


def ema_stack_signal(close: float, fast: float, medium: float, slow: float) -> int:
    """Return 1 for the long stack, -1 for the short stack, or 0 otherwise."""
    if fast > medium > slow and close > fast:
        return 1
    if fast < medium < slow and close < fast:
        return -1
    return 0


def bracket_levels(
    close: float,
    atr: float,
    side: int,
    stop_atr_multiple: float,
    take_profit_atr_multiple: float,
) -> tuple[float, float]:
    """Return the fixed stop and take-profit prices for an entry signal."""
    if side > 0:
        return close - stop_atr_multiple * atr, close + take_profit_atr_multiple * atr
    if side < 0:
        return close + stop_atr_multiple * atr, close - take_profit_atr_multiple * atr
    raise ValueError("side must be 1 or -1")


class TripleEmaStochRsiAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 8
    ema_medium: PositiveInt = 14
    ema_slow: PositiveInt = 50
    stoch_k: PositiveInt = 3
    stoch_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    stop_atr_multiple: PositiveFloat = 1.0
    take_profit_atr_multiple: PositiveFloat = 4.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class TripleEmaStochRsiAtrBracket(Strategy):
    """Triple EMA trend entries with fixed ATR stop and take-profit levels.

    FMZ strategy 440453 calculates Stochastic RSI but explicitly disables both
    oscillator entry conditions. Its parameters remain in the config to retain
    the representable source defaults without changing the active signal.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.1 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The fixed ATR
    bracket stays the loss exit; a hit cancels open orders and latches reduce-only closes
    until flat with nothing pending. After a restart the bracket is rebuilt from the
    actual average entry and the current ATR; a position without a strategy record, or
    one that cannot be re-bracketed yet, is closed.
    """

    def __init__(self, config: TripleEmaStochRsiAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_atr_multiple <= 100.0:
            raise ValueError("stop_atr_multiple must be between 0.1 and 100")
        if not 0.1 <= config.take_profit_atr_multiple <= 100.0:
            raise ValueError("take_profit_atr_multiple must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self._fast_ema = ExponentialMovingAverage(int(config.ema_fast))
        self._medium_ema = ExponentialMovingAverage(int(config.ema_medium))
        self._slow_ema = ExponentialMovingAverage(int(config.ema_slow))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        values = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if not in_position:
            self._clear_bracket()
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if in_position:
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                # Restart without local bracket state: rebuild from the actual average entry.
                entry = self._entry_price()
                if entry is None or values is None:
                    self._latch_exit(True)
                    return
                self._stop_price, self._take_profit_price = bracket_levels(
                    entry,
                    values[1],
                    1 if is_long else -1,
                    float(self.config.stop_atr_multiple),
                    float(self.config.take_profit_atr_multiple),
                )
            if self._bracket_hit(bar, is_long=is_long, is_short=is_short):
                self._clear_bracket()
                self._latch_exit(True)
                return

        if values is None or self._has_pending():
            return
        close, atr, signal = values
        side = None
        if signal > 0 and not is_long:
            side = OrderSide.BUY
        elif signal < 0 and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the old side reduce-only first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.close_all_positions(iid, reduce_only=True)
            self._clear_bracket()
            return
        self._enter(side, close, atr)

    def _advance(self, bar: Bar) -> tuple[float, float, int] | None:
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._medium_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._atr.handle_bar(bar)
        if not all(
            indicator.initialized
            for indicator in (self._fast_ema, self._medium_ema, self._slow_ema, self._atr)
        ):
            return None

        signal = ema_stack_signal(
            close,
            float(self._fast_ema.value),
            float(self._medium_ema.value),
            float(self._slow_ema.value),
        )
        return close, float(self._atr.value), signal

    def _bracket_hit(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        if is_short:
            return high >= self._stop_price or low <= self._take_profit_price
        self._clear_bracket()
        return False

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr)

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
        self._deferred_entry = None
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

    def _enter(self, side: OrderSide, price: float, atr: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._stop_price, self._take_profit_price = bracket_levels(
            price,
            atr,
            1 if side == OrderSide.BUY else -1,
            float(self.config.stop_atr_multiple),
            float(self.config.take_profit_atr_multiple),
        )
        return True

    def _quantity(self, price: float):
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

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._medium_ema.reset()
        self._slow_ema.reset()
        self._atr.reset()
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
