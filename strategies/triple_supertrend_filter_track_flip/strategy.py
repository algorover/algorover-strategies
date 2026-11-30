from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-supertrend-filter-track-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _ClassicSupertrend:
    """Pine v4 classic SuperTrend with trend 1/-1 flip signals."""

    def __init__(self, period: int, multiplier: float) -> None:
        self._atr = _WilderAtr(period)
        self.multiplier = multiplier
        self.trend = 1
        self.prev_trend = 1
        self.up: float | None = None
        self.dn: float | None = None
        self.up1: float | None = None
        self.dn1: float | None = None
        self._prev_close: float | None = None

    def update(self, src: float, high: float, low: float, close: float) -> tuple[int, bool, bool, float | None, float | None]:
        atr = self._atr.update(high, low, close)
        if atr is None:
            return self.trend, False, False, None, None

        up = src - self.multiplier * atr
        dn = src + self.multiplier * atr
        prev_close = self._prev_close if self._prev_close is not None else close
        if self.up1 is not None and self.dn1 is not None:
            up = max(up, self.up1) if prev_close > self.up1 else up
            dn = min(dn, self.dn1) if prev_close < self.dn1 else dn

        trend_prev = self.trend
        if self.up1 is not None and self.dn1 is not None:
            if trend_prev == -1 and close > self.dn1:
                trend = 1
            elif trend_prev == 1 and close < self.up1:
                trend = -1
            else:
                trend = trend_prev
        else:
            trend = 1

        buy = trend == 1 and trend_prev == -1
        sell = trend == -1 and trend_prev == 1
        self.up1, self.dn1 = up, dn
        self.up, self.dn = up, dn
        self.prev_trend = trend_prev
        self.trend = trend
        self._prev_close = close
        return trend, buy, sell, self.up, self.dn


class TripleSupertrendFilterTrackFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    main_atr_period: PositiveInt = 4
    main_atr_multiplier: PositiveFloat = 4.7
    deputy_atr_period: PositiveInt = 8
    deputy_atr_multiplier: PositiveFloat = 1.5
    filter_atr_period: PositiveInt = 10
    filter_atr_multiplier: PositiveFloat = 5.0
    tp_extension_ratio: PositiveFloat = 0.382
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleSupertrendFilterTrackFlip(Strategy):
    """Triple SuperTrend consensus entries with band trail and fib TP.

    FMZ index 5512 (追踪型超级趋势策略Tracking-Supertrend-Strategy.md). Executable
    Pine: main hl2 SuperTrend plus deputy/filter ohlc4 SuperTrends; long when
    main or deputy buy aligns with filter uptrend (and mirror short); in-position
    stop at main ``up``/``dn`` bands and take-profit at 0.382 extension. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source band stop / take-profit exit closes reduce-only and latches until flat;
    a same-bar entry signal is deferred to ``on_position_closed`` and opens only once
    the account is flat with nothing pending. A position without recorded band state
    (restart) or without a strategy position record is closed through the latch.
    """

    def __init__(self, config: TripleSupertrendFilterTrackFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._main = _ClassicSupertrend(int(config.main_atr_period), float(config.main_atr_multiplier))
        self._deputy = _ClassicSupertrend(int(config.deputy_atr_period), float(config.deputy_atr_multiplier))
        self._filter = _ClassicSupertrend(int(config.filter_atr_period), float(config.filter_atr_multiplier))
        self._take_profit_price = 0.0
        self._vol_stop_price = 0.0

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
        state = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        unprotected = in_position and (
            self._entry_price() is None
            or (self._vol_stop_price <= 0.0 and self._take_profit_price <= 0.0)
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        if in_position and self._exit_hit(long=is_long, high=high, low=low):
            self._take_profit_price = self._vol_stop_price = 0.0
            self._latch_exit(True)
            # Source re-enters on the exit bar; open only after the close fills and nothing is pending.
            self._deferred_entry = self._entry_plan(state, close)
            return

        if in_position:
            if is_long and state["main_up"] is not None:
                self._vol_stop_price = state["main_up"]
            elif is_short and state["main_dn"] is not None:
                self._vol_stop_price = state["main_dn"]
            return

        plan = self._entry_plan(state, close)
        if plan is not None:
            self._open(plan)

    def _signals(self, bar: Bar) -> dict | None:
        return self._advance(bar, trade=True)

    def _entry_plan(self, state: dict, close: float) -> tuple[OrderSide, float, float, float] | None:
        ratio = float(self.config.tp_extension_ratio)
        if state["long_sig"]:
            up = state["main_up"]
            return OrderSide.BUY, close, up, close + (close - up) * ratio
        if state["short_sig"]:
            dn = state["main_dn"]
            return OrderSide.SELL, close, dn, close - (dn - close) * ratio
        return None

    def _open(self, plan: tuple[OrderSide, float, float, float]) -> None:
        side, price, stop, take_profit = plan
        self._vol_stop_price = stop
        self._take_profit_price = take_profit
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        plan = self._deferred_entry
        self._deferred_entry = None
        if not self._is_flat() or self._has_pending():
            return
        self._exit_pending = False
        self._open(plan)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        hl2 = (high + low) / 2.0
        ohlc4 = (open_ + high + low + close) / 4.0

        main_trend, main_buy, main_sell, main_up, main_dn = self._main.update(hl2, high, low, close)
        _, dep_buy, dep_sell, _, _ = self._deputy.update(ohlc4, high, low, close)
        filt_trend, _, _, _, _ = self._filter.update(ohlc4, high, low, close)

        if main_up is None or main_dn is None or not trade:
            return None

        long_sig = (main_buy and filt_trend == 1) or (dep_buy and main_trend == 1 and filt_trend == 1)
        short_sig = (main_sell and filt_trend == -1) or (dep_sell and main_trend == -1 and filt_trend == -1)
        return {
            "long_sig": long_sig,
            "short_sig": short_sig,
            "main_up": main_up,
            "main_dn": main_dn,
        }

    def _exit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._vol_stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            stop_hit = self._vol_stop_price > 0.0 and low <= self._vol_stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            return stop_hit or tp_hit
        stop_hit = self._vol_stop_price > 0.0 and high >= self._vol_stop_price
        tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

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
        self._main = _ClassicSupertrend(int(self.config.main_atr_period), float(self.config.main_atr_multiplier))
        self._deputy = _ClassicSupertrend(int(self.config.deputy_atr_period), float(self.config.deputy_atr_multiplier))
        self._filter = _ClassicSupertrend(int(self.config.filter_atr_period), float(self.config.filter_atr_multiplier))
        self._take_profit_price = 0.0
        self._vol_stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
