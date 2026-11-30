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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-hist-atr-bracket-flip"


STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str = "stop_loss_pct") -> None:
    if not STOP_LOSS_PCT_MIN <= float(value) <= STOP_LOSS_PCT_MAX:
        raise ValueError(f"{name} must be within [{STOP_LOSS_PCT_MIN}, {STOP_LOSS_PCT_MAX}]")


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class MacdHistAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    atr_period: PositiveInt = 14
    take_profit_atr_mult: PositiveFloat = 10.0
    stop_loss_atr_mult: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdHistAtrBracketFlip(Strategy):
    """MACD histogram shade flip entries with ATR brackets.

    FMZ index 3730 (Enhanced-Price-Volume-Trend-Momentum-Strategy.md). Long on
    dark-red to light-red histogram transition below zero; short on dark-green to
    light-green above zero. Brackets use bar low/high for stops and close for
    take-profit ATR multiples. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): one netting position. Openings
    are sized by the shared capital-fraction decision with the Runtime exposure
    snapshot (no account-balance reads); brackets are recorded only for a submitted
    entry. A signal against an open position closes reduce-only first and opens the
    new side (with its signal-bar brackets) only once ``on_position_closed`` proves
    the account flat with nothing pending (same bar only). Bracket exits cancel open
    orders and latch reduce-only closes until actually flat; a position without
    recorded brackets (e.g. after a restart) is closed via the latch.
    """

    def __init__(self, config: MacdHistAtrBracketFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        _validate_stop(config.stop_loss_atr_mult, "stop_loss_atr_mult")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self._hist_prev: float | None = None
        self._hist_prev2: float | None = None
        self._atr = AverageTrueRange(
            int(config.atr_period),
            MovingAverageType.WILDER,
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            unprotected = self._stop_price <= 0.0 or self._take_profit_price <= 0.0
            if (
                unprotected
                or (is_long and self._brackets_hit_long(high, low))
                or (is_short and self._brackets_hit_short(high, low))
            ):
                self._clear_brackets()
                self._latch_exit()
                return

        if signals is None:
            return
        long_entry, short_entry = signals
        atr = float(self._atr.value)
        if self.config.allow_long and long_entry:
            if is_short:
                self._reverse(OrderSide.BUY, close, low, atr)
            elif not is_long:
                self._open(OrderSide.BUY, close, low, atr)
        elif self.config.allow_short and short_entry:
            if is_long:
                self._reverse(OrderSide.SELL, close, high, atr)
            elif not is_short:
                self._open(OrderSide.SELL, close, high, atr)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        fast = int(self.config.fast_length)
        slow = int(self.config.slow_length)
        signal_len = int(self.config.signal_length)
        self._fast_ema = _ema_next(self._fast_ema, close, fast)
        self._slow_ema = _ema_next(self._slow_ema, close, slow)
        if self._fast_ema is None or self._slow_ema is None:
            return None
        macd = self._fast_ema - self._slow_ema
        self._signal_ema = _ema_next(self._signal_ema, macd, signal_len)
        if self._signal_ema is None or not self._atr.initialized:
            return None
        hist = macd - self._signal_ema
        long_entry = False
        short_entry = False
        if self._hist_prev is not None and self._hist_prev2 is not None and trade:
            dark_green_prev = self._hist_prev >= 0.0 and self._hist_prev <= self._hist_prev2
            light_green = hist >= 0.0 and hist > self._hist_prev
            dark_red_prev = self._hist_prev < 0.0 and self._hist_prev <= self._hist_prev2
            light_red = hist < 0.0 and hist > self._hist_prev
            long_entry = dark_red_prev and light_red
            short_entry = dark_green_prev and light_green
        self._hist_prev2 = self._hist_prev
        self._hist_prev = hist
        if not trade:
            return None
        return long_entry, short_entry

    def _set_brackets_long(self, close: float, low: float, atr: float) -> None:
        self._stop_price = low - float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr

    def _set_brackets_short(self, close: float, high: float, atr: float) -> None:
        self._stop_price = high + float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = close - float(self.config.take_profit_atr_mult) * atr

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _brackets_hit_long(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _brackets_hit_short(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _open(self, side: OrderSide, close: float, extreme: float, atr: float) -> None:
        """Submit a sized entry and record its source brackets only when submitted."""
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._set_brackets_long(close, extreme, atr)
        else:
            self._set_brackets_short(close, extreme, atr)

    def _reverse(self, side: OrderSide, close: float, extreme: float, atr: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, close, extreme, atr)
        self._clear_brackets()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, extreme, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._open(side, close, extreme, atr)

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
        self._fast_ema = None
        self._slow_ema = None
        self._signal_ema = None
        self._hist_prev = None
        self._hist_prev2 = None
        self._atr.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
