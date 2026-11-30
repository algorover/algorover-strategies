from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "engulfing-bb-r-bracket-long"


class EngulfingBbRBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    min_volume: PositiveFloat = 1000000.0
    bb_length: PositiveInt = 40
    bb_mult: PositiveFloat = 2.5
    r_scale: PositiveFloat = 0.4
    reward_r_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class EngulfingBbRBracketLong(Strategy):
    """Bullish engulfing long with Bollinger-width R stop and 4R target.

    FMZ index 4510 (布林带风险管理的看涨吞没策略量化交易系统-Bullish-Engulfing-Quantitative-Trading-System-with-Bollinger-Bands-Risk-Management.md).
    Long when close > open, prior close < prior open, close > prior open, open < prior
    close, and volume > ``min_volume``. R = ``r_scale * (1 - lower/upper)`` from BB(40, 2.5).
    Stop at entry * (1 - R); take-profit at entry * (1 + 4R), checked on low/high.
    Pine sizes by 0.75% equity / R; this port uses managed ``order_fraction`` 0.3.
    Pine ``strategy.entry(..., limit=close)`` is filled as a market at the signal close.
    While in position Pine recomputes stop/take from ``entryPrice`` and the current-bar
    ``R`` each bar; 2026-08-19 review fix mirrors that refresh plus same-bar bracket checks.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    entry-anchored R stop is the loss exit; an open position without recorded
    brackets (e.g. after restart) re-anchors them at the actual average fill.
    A bracket hit cancels orders and latches reduce-only closes until actually
    flat with no working orders (no entry on that bar); a same-bar hit on the
    entry bar latches the exit for the next bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart bracket
    rebuild and exit latch.
    """

    def __init__(self, config: EngulfingBbRBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.r_scale < 0.5:
            raise ValueError("r_scale must be in [0.01, 0.5) so the stop stays positive")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._entry_price = 0.0
        self._r_value = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, r_value = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and not self._exit_pending:
            if self._entry_price <= 0.0:
                self._rebuild_brackets(r_value)
            elif r_value > 0.0:
                self._refresh_brackets(r_value)
            if not self._exit_pending and self._bracket_hit(high=high, low=low):
                self._exit_pending = True
                self._clear_brackets()
        if self._exit_pending:
            self._run_exit_latch()
            return

        if long_sig and not is_long and not self._has_pending() and r_value > 0.0:
            if not self._enter(OrderSide.BUY, close):
                return
            self._entry_price = close
            self._r_value = r_value
            self._refresh_brackets(r_value)
            if self._bracket_hit(high=high, low=low):
                # Source same-bar bracket check: close once the entry has filled.
                self._exit_pending = True
                self._clear_brackets()

    def _rebuild_brackets(self, r_value: float) -> None:
        """Re-anchor lost brackets at the actual average fill, else latch an exit."""
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0 or r_value <= 0.0:
            self._exit_pending = True
            return
        self._entry_price = avg
        self._refresh_brackets(r_value)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, float]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close
        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        r_value = 0.0
        bands_ready = len(self._closes) >= bb_len
        if bands_ready:
            window = list(self._closes)
            basis = sum(window) / bb_len
            stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
            upper = basis + float(self.config.bb_mult) * stdev
            lower = basis - float(self.config.bb_mult) * stdev
            if upper > 0.0:
                r_value = float(self.config.r_scale) * (1.0 - lower / upper)
        engulfing = (
            prev_open is not None
            and prev_close is not None
            and close > open_
            and prev_close < prev_open
            and close > prev_open
            and open_ < prev_close
            and volume > float(self.config.min_volume)
        )
        self._prev_open = open_
        self._prev_close = close
        if not trade or not bands_ready:
            return False, r_value
        return engulfing, r_value

    def _refresh_brackets(self, r_value: float) -> None:
        self._r_value = r_value
        self._stop_price = self._entry_price * (1.0 - r_value)
        self._take_profit_price = self._entry_price * (
            1.0 + float(self.config.reward_r_mult) * r_value
        )

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._r_value = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False
            self._clear_brackets()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_open = None
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
