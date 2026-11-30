from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.orders import LimitOrder
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        denom = self.period * (self.period + 1) / 2.0
        return sum((index + 1) * item for index, item in enumerate(self._values)) / denom


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(period**0.5))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self._previous_close: float | None = None
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + true_range) / self.period
        return self.value


class _SslExitLine:
    """Pine SSL Hybrid EXIT channel (HMA on high/low with sticky Hlv3)."""

    def __init__(self, length: int) -> None:
        self._hma_high = _HmaStream(length)
        self._hma_low = _HmaStream(length)
        self._hlv = 0
        self.exit_line: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        exit_high = self._hma_high.update(high)
        exit_low = self._hma_low.update(low)
        if exit_high is None or exit_low is None:
            return None
        if close > exit_high:
            self._hlv = 1
        elif close < exit_low:
            self._hlv = -1
        self.exit_line = exit_high if self._hlv < 0 else exit_low
        return self.exit_line


class _SslBaselineFilter:
    """Optional SSL1 baseline filter from the source (HMA on high/low, length 60)."""

    def __init__(self, length: int) -> None:
        self._hma_high = _HmaStream(length)
        self._hma_low = _HmaStream(length)
        self._hlv = 0
        self.ssl_line: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        ema_high = self._hma_high.update(high)
        ema_low = self._hma_low.update(low)
        if ema_high is None or ema_low is None:
            return True, True
        if close > ema_high:
            self._hlv = 1
        elif close < ema_low:
            self._hlv = -1
        self.ssl_line = ema_high if self._hlv < 0 else ema_low
        assert self.ssl_line is not None
        return close > self.ssl_line, close < self.ssl_line


STRATEGY_SLUG = "ssl-exit-arrow-atr-bracket-flip"


class SslExitArrowAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    exit_length: PositiveInt = 15
    ssl_baseline_length: PositiveInt = 60
    atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 1.8
    dca1_atr_multiplier: PositiveFloat = 0.1
    dca2_atr_multiplier: PositiveFloat = 0.3
    dca3_atr_multiplier: PositiveFloat = 0.7
    dca1_exit_pct: PositiveFloat = 20.0
    dca2_exit_pct: PositiveFloat = 40.0
    dca3_exit_pct: PositiveFloat = 40.0
    use_ssl_filter: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class SslExitArrowAtrBracketFlip(Strategy):
    """SSL Hybrid EXIT arrow cross with ATR DCA limits and bracket stop.

    FMZ index 5534 (逐日缠绕分心线量化策略SSL-Hybrid-Exit-Arrow-Quant-Strategy.md).
    Executable Pine uses ``codiff`` from ``crossover(close, sslExit)`` /
    ``crossover(sslExit, close)``; optional SSL baseline filter defaults off;
    three ATR-scaled limit DCA legs with shared ATR stop. QQE filter omitted
    (default off in source). Pine explicitly sizes
    ``total_tokens = strategy.equity * 0.10 / close`` (unlike most ports where
    Pine leaves qty unspecified) — ``order_fraction`` (leverage 1) keeps Pine's
    literal ``0.10`` budget, split 20/40/40 across the three DCA legs.

    Changelog 2026-08-21: restore Pine state machine (``in_ssl_long`` /
    ``in_ssl_short``), limit DCA legs, and exit-before-entry ``codiff`` flow;
    sizing matches Pine's literal 10% equity, not the platform's generic 0.30
    default (which only applies when Pine's own qty is unspecified).

    Changelog 2026-08-21 (signal audit): stop check no longer short-circuits
    ``_advance`` — Pine recomputes ``ExitHigh``/``ExitLow``/``sslExit``/``atr``
    unconditionally every bar regardless of whether a stop fills, so skipping
    the update on a stop-triggered bar was silently dropping that bar from the
    HMA/ATR rolling windows and staling ``_prev_close``/``_prev_exit`` for the
    next crossover check. DCA leg sizing now clamps against Pine's
    ``remaining_percent`` budget (``min(dca_i_pct, remaining)``) instead of
    normalizing the three percentages, matching Pine exactly whenever the
    configured DCA percentages don't sum to 100.

    Strategy Refactor V3: the Pine 10% budget is ``order_fraction`` of
    ``initial_capital x leverage``. The three source-bounded DCA limit legs are resting
    opening orders; each is sized by the shared managed capital-fraction decision with
    ``strategy_size_multiplier = leg percent / 100`` (legs sum to at most 100%, so the
    envelope holds ``order_fraction``). Later legs of the same signal exclude earlier
    legs from the Runtime snapshot and add them back at their submitted notional, so each
    leg is counted exactly once; a rejected leg stops the remaining legs. New legs are
    submitted only while flat with no pending orders: an opposite signal first cancels
    stale legs and closes the old side reduce-only, and the new legs follow on
    ``on_position_closed`` / ``on_order_canceled``. The ATR stop is checked on each
    completed bar; a position without a recorded stop (restart) rebuilds it from the
    actual average entry price and the current ATR, or exits when ATR is unavailable or
    no strategy position record exists. Stop exits cancel all orders and close
    reduce-only through a latch (no entries) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing, deferred
    reversal legs, stop rebuild and exit latch.
    """

    def __init__(self, config: SslExitArrowAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit = _SslExitLine(int(config.exit_length))
        self._ssl_filter = _SslBaselineFilter(int(config.ssl_baseline_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_exit: float | None = None
        self._in_ssl_long = False
        self._in_ssl_short = False
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._pending_entry_ids: set[str] = set()
        self._exit_pending = False
        self._armed: tuple[OrderSide, float, float] | None = None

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
        # Armed DCA legs belong to the signal bar that produced them only.
        self._armed = None
        # Pine recomputes ExitHigh/ExitLow/sslExit/atr unconditionally every
        # bar; the stop check is an independent broker-fill concern and must
        # not skip indicator updates (skipping would drop that bar's high/low
        # from the HMA/ATR rolling windows, permanently offsetting them vs
        # Pine and staling _prev_close/_prev_exit for the next crossover
        # comparison).
        exiting = self._check_stop(bar)
        signals = self._advance(bar, trade=True)
        if exiting or signals is None:
            return
        codiff, ssl_long_ok, ssl_short_ok = signals
        if codiff == 0:
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        atr = self._atr.value
        if atr is None:
            return

        if codiff == -1:
            self._close_long_legs(trade_id)
        if codiff == 1:
            self._close_short_legs(trade_id)

        if codiff == 1 and ssl_long_ok and not self._in_ssl_long:
            self._cancel_all_entries(trade_id)
            if self._in_ssl_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._in_ssl_short = False
            self._in_ssl_long = True
            self._in_ssl_short = False
            self._long_stop = close - atr * float(self.config.stop_atr_multiplier)
            self._short_stop = None
            self._armed = (OrderSide.BUY, close, atr)
            self._submit_armed()
        elif codiff == -1 and ssl_short_ok and not self._in_ssl_short:
            self._cancel_all_entries(trade_id)
            if self._in_ssl_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._in_ssl_long = False
            self._in_ssl_short = True
            self._in_ssl_long = False
            self._short_stop = close + atr * float(self.config.stop_atr_multiplier)
            self._long_stop = None
            self._armed = (OrderSide.SELL, close, atr)
            self._submit_armed()

        self._sync_ssl_state(trade_id)

    def _submit_armed(self) -> None:
        """Submit armed DCA legs only while flat with no pending orders."""
        if self._armed is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending():
            return  # on_position_closed / on_order_canceled retry
        side, close, atr = self._armed
        self._armed = None
        if side == OrderSide.BUY:
            self._submit_long_dca(self.config.instrument_id, close, atr)
        else:
            self._submit_short_dca(self.config.instrument_id, close, atr)

    def _check_stop(self, bar: Bar) -> bool:
        """Check the ATR stop on the completed bar; True while a latched exit is in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        hit = False
        if in_position and not self._exit_pending:
            stop = self._long_stop if is_long else self._short_stop
            if stop is None:
                stop = self._rebuild_stop(is_long=is_long)
            if stop is None:
                hit = True
            elif is_long:
                hit = bar.low.as_double() <= stop
            else:
                hit = bar.high.as_double() >= stop
        if not (self._exit_pending or hit):
            return False
        self._in_ssl_long = False
        self._in_ssl_short = False
        self._long_stop = None
        self._short_stop = None
        return self._latch_exit(in_position)

    def _rebuild_stop(self, *, is_long: bool) -> float | None:
        """Restore a missing stop from the actual average entry price and current ATR."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr = self._atr.value
        if not positions or atr is None:
            return None
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return None
        distance = atr * float(self.config.stop_atr_multiplier)
        if is_long:
            self._long_stop = entry - distance
            return self._long_stop
        self._short_stop = entry + distance
        return self._short_stop

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._armed = None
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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[int, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update(high, low, close)
        exit_line = self._exit.update(high, low, close)
        ssl_long, ssl_short = self._ssl_filter.update(high, low, close)
        if exit_line is None:
            return None

        codiff = 0
        if trade and self._prev_close is not None and self._prev_exit is not None:
            if _crossed_over(self._prev_close, self._prev_exit, close, exit_line):
                codiff = 1
            elif _crossed_under(self._prev_close, self._prev_exit, close, exit_line):
                codiff = -1

        ssl_long_ok = ssl_long if self.config.use_ssl_filter else True
        ssl_short_ok = ssl_short if self.config.use_ssl_filter else True

        self._prev_close = close
        self._prev_exit = exit_line
        if not trade:
            return None
        return codiff, ssl_long_ok, ssl_short_ok

    def _leg_percents(self) -> list[float]:
        # Pine clamps each leg against the remaining budget rather than
        # normalizing the three percentages (only identical when they sum to
        # 100, as the shipped 20/40/40 default does):
        #   remaining_percent = 100
        #   dca1_percent = min(dca1_exit_percentage, remaining_percent); remaining -= dca1_percent
        #   ... (repeated for dca2/dca3)
        remaining_pct = 100.0
        percents = []
        for exit_pct in (
            float(self.config.dca1_exit_pct),
            float(self.config.dca2_exit_pct),
            float(self.config.dca3_exit_pct),
        ):
            leg_pct = min(exit_pct, remaining_pct)
            remaining_pct -= leg_pct
            percents.append(leg_pct)
        return percents

    def _submit_long_dca(self, trade_id: InstrumentId, close: float, atr: float) -> None:
        prices = (
            close - atr * float(self.config.dca1_atr_multiplier),
            close - atr * float(self.config.dca2_atr_multiplier),
            close - atr * float(self.config.dca3_atr_multiplier),
        )
        self._submit_dca(trade_id, OrderSide.BUY, close, prices)

    def _submit_short_dca(self, trade_id: InstrumentId, close: float, atr: float) -> None:
        prices = (
            close + atr * float(self.config.dca1_atr_multiplier),
            close + atr * float(self.config.dca2_atr_multiplier),
            close + atr * float(self.config.dca3_atr_multiplier),
        )
        self._submit_dca(trade_id, OrderSide.SELL, close, prices)

    def _submit_dca(
        self,
        trade_id: InstrumentId,
        side: OrderSide,
        close: float,
        prices: tuple[float, float, float],
    ) -> None:
        """Size and submit each source leg; later legs count earlier ones exactly once."""
        assert self.instrument is not None
        if close <= 0.0:
            return
        multiplier = float(self.instrument.multiplier)
        prior_legs: list[tuple[str, float]] = []
        for leg_pct, entry_price in zip(self._leg_percents(), prices, strict=True):
            if leg_pct <= 0.0 or entry_price <= 0.0:
                continue
            quantity = self._qty(close, leg_pct / 100.0, tuple(prior_legs))
            if quantity is None:
                return
            client_order_id = self._submit_limit(trade_id, side, entry_price, quantity)
            if client_order_id is not None:
                prior_legs.append(
                    (client_order_id, float(quantity) * max(entry_price, close) * multiplier),
                )

    def _qty(
        self,
        price: float,
        size_multiplier: float = 1.0,
        prior_legs: tuple[tuple[str, float], ...] = (),
    ):
        """Size one DCA leg from the Runtime snapshot plus this signal's earlier legs.

        Earlier legs are excluded from the snapshot and added back explicitly at their
        submitted notional so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _submit_limit(
        self,
        trade_id: InstrumentId,
        side: OrderSide,
        price: float,
        quantity,
    ) -> str | None:
        """Submit one resting opening limit leg (reserved exposure until filled)."""
        assert self.instrument is not None
        try:
            limit_price = self.instrument.make_price(price)
        except ValueError:
            return None
        order = self.order_factory.limit(
            instrument_id=trade_id,
            order_side=side,
            quantity=quantity,
            price=limit_price,
        )
        self._pending_entry_ids.add(str(order.client_order_id))
        self.submit_order(order)
        return str(order.client_order_id)

    def _cancel_all_entries(self, trade_id: InstrumentId) -> None:
        for order in self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id):
            if isinstance(order, LimitOrder):
                self.cancel_order(order)
                self._pending_entry_ids.discard(str(order.client_order_id))

    def _close_long_legs(self, trade_id: InstrumentId) -> None:
        self._cancel_all_entries(trade_id)
        if self.portfolio.is_net_long(trade_id):
            self.close_all_positions(trade_id, reduce_only=True)
        self._in_ssl_long = False
        self._in_ssl_short = False
        self._long_stop = None

    def _close_short_legs(self, trade_id: InstrumentId) -> None:
        self._cancel_all_entries(trade_id)
        if self.portfolio.is_net_short(trade_id):
            self.close_all_positions(trade_id, reduce_only=True)
        self._in_ssl_long = False
        self._in_ssl_short = False
        self._short_stop = None

    def _sync_ssl_state(self, trade_id: InstrumentId) -> None:
        if not self.portfolio.is_net_long(trade_id) and not self.portfolio.is_net_short(trade_id):
            if not self._pending_entry_ids and self._armed is None:
                self._in_ssl_long = False
                self._in_ssl_short = False

    def on_order_filled(self, event) -> None:
        self._pending_entry_ids.discard(str(event.client_order_id))

    def on_order_canceled(self, event) -> None:
        self._pending_entry_ids.discard(str(event.client_order_id))
        self._submit_armed()

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._submit_armed()

    def on_order_rejected(self, event) -> None:
        self._pending_entry_ids.discard(str(event.client_order_id))

    def on_stop(self) -> None:
        self._armed = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit = _SslExitLine(int(self.config.exit_length))
        self._ssl_filter = _SslBaselineFilter(int(self.config.ssl_baseline_length))
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._prev_close = None
        self._prev_exit = None
        self._in_ssl_long = False
        self._in_ssl_short = False
        self._long_stop = None
        self._short_stop = None
        self._pending_entry_ids.clear()
        self._exit_pending = False
        self._armed = None
