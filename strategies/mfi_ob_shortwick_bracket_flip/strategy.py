from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def money_flow_index(closes: deque[float], volumes: deque[float], period: int) -> float | None:
    if len(closes) < period + 1 or len(volumes) < period + 1:
        return None
    pos = neg = 0.0
    px = list(closes)[-(period + 1) :]
    vol = list(volumes)[-(period + 1) :]
    for i in range(1, len(px)):
        raw = px[i] * vol[i]
        if px[i] > px[i - 1]:
            pos += raw
        elif px[i] < px[i - 1]:
            neg += raw
    if neg <= 0.0:
        return 100.0 if pos > 0.0 else 50.0
    ratio = pos / neg
    return 100.0 - (100.0 / (1.0 + ratio))


STRATEGY_SLUG = "mfi-ob-shortwick-bracket-flip"


class MfiObShortwickBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mfi_period: PositiveInt = 3
    overbought_level: PositiveFloat = 100.0
    oversold_level: float = 0.0
    body_threshold: PositiveFloat = 0.5
    use_ma_filter: bool = True
    ma_length: PositiveInt = 80
    stop_pct_increment: PositiveFloat = 3.0
    take_profit_rr: PositiveFloat = 2.2
    allow_long: bool = True
    allow_short: bool = True
    allow_direct_reverse: bool = True
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MfiObShortwickBracketFlip(Strategy):
    """MFI extreme with short-wick candle entries and day-range brackets.

    FMZ index 5098 (Money-Flow-Index-5-Minute-Strategy-Across-Time-and-Space.md).
    Long when prior MFI equals ``overbought_level`` (100), current bar is bullish
    with body > threshold×range, and optional close>SMA filter. Short mirror at
    oversold 0. Strategy stop uses session low/high with ``stop_pct_increment``;
    take-profit at ``take_profit_rr``× risk. Direct position reverse enabled by
    default. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    2026-08-20: MFI direction uses ``close`` (Pine ``mfi(close,…)``), not typical
    price; strategy stop anchors to UTC day-open bar low/high only.

    The net account holds one position. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A reversal
    closes the open side reduce-only first and defers the new entry (with its bracket
    levels fixed at the signal bar) until ``on_position_closed`` proves the account flat
    with no pending orders. An open position without recorded bracket levels (e.g. after
    a restart; the session stop cannot be reconstructed) is closed through a persistent
    exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversals
    and exit latch for unprotected positions.
    """

    def __init__(self, config: MfiObShortwickBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_pct_increment < 100.0:
            raise ValueError("stop_pct_increment must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mfi_closes: deque[float] = deque(maxlen=int(config.mfi_period) + 2)
        self._volumes: deque[float] = deque(maxlen=int(config.mfi_period) + 2)
        self._sma = SimpleMovingAverage(int(config.ma_length))
        self._prev_mfi: float | None = None
        self._session_day: int | None = None
        self._session_low = 0.0
        self._session_high = 0.0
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_price <= 0.0:
            # Unprotected position (no recorded session bracket): exit rather than hold.
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
        if in_position:
            if (is_long and (low <= self._stop_price or high >= self._take_profit_price)) or (
                is_short and (high >= self._stop_price or low <= self._take_profit_price)
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_sig and self.config.allow_long:
            if not is_long:
                self._open(OrderSide.BUY, close, *self._long_brackets(close))
        elif short_sig and self.config.allow_short:
            if not is_short:
                self._open(OrderSide.SELL, close, *self._short_brackets(close))

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price, stop, take_profit)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._mfi_closes.append(close)
        self._volumes.append(volume)
        self._sma.update_raw(close)
        self._update_session(bar, low=low, high=high)

        mfi = money_flow_index(self._mfi_closes, self._volumes, int(self.config.mfi_period))
        span = high - low
        body = abs(close - open_)
        short_wick = span > 0.0 and body > span * float(self.config.body_threshold)
        ma_ok_long = (not self.config.use_ma_filter) or (
            self._sma.initialized and close > float(self._sma.value)
        )
        ma_ok_short = (not self.config.use_ma_filter) or (
            self._sma.initialized and close < float(self._sma.value)
        )
        long_sig = False
        short_sig = False
        if trade and mfi is not None and self._prev_mfi is not None:
            long_sig = (
                self._prev_mfi == float(self.config.overbought_level)
                and close > open_
                and short_wick
                and ma_ok_long
            )
            short_sig = (
                self._prev_mfi == float(self.config.oversold_level)
                and close < open_
                and short_wick
                and ma_ok_short
            )
        if mfi is not None:
            self._prev_mfi = mfi
        return long_sig, short_sig

    def _update_session(self, bar: Bar, *, low: float, high: float) -> None:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = ts.year * 10000 + ts.month * 100 + ts.day
        if self._session_day != day_key:
            self._session_day = day_key
            self._session_low = low
            self._session_high = high

    def _long_brackets(self, entry: float) -> tuple[float, float]:
        inc = float(self.config.stop_pct_increment) / 100.0
        stop_ref = self._session_low * (1.0 - inc)
        risk = max(entry - stop_ref, entry * 0.001)
        return stop_ref, entry + risk * float(self.config.take_profit_rr)

    def _short_brackets(self, entry: float) -> tuple[float, float]:
        inc = float(self.config.stop_pct_increment) / 100.0
        stop_ref = self._session_high * (1.0 + inc)
        risk = max(stop_ref - entry, entry * 0.001)
        return stop_ref, entry - risk * float(self.config.take_profit_rr)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
        self._mfi_closes.clear()
        self._volumes.clear()
        self._sma.reset()
        self._prev_mfi = None
        self._session_day = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
