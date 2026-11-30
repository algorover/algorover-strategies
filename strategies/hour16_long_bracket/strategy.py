from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "hour16-long-bracket"


class Hour16LongBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_target_pct: PositiveFloat = 0.004
    stop_loss_pct: PositiveFloat = 0.002
    entry_hour_utc: PositiveInt = 16
    hard_stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Hour16LongBracket(Strategy):
    """Long-only at a fixed UTC hour with percent take-profit and stop-loss.

    FMZ index 4769 (机械化交易策略Mechanical-Trading-Strategy.md). Executable Pine
    enters long when ``hour(time) == 16`` and attaches ``strategy.exit`` limit/stop
    at ``close ± close * profitTarget/stopLoss`` on that bar; each subsequent hour-16
    bar refreshes the bracket from that bar's close while still long. Source
    ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-20: refresh TP/SL on hour-16 bars when already long.

    Strategy Refactor V3: the shared managed capital-fraction decision with the Runtime
    exposure snapshot replaces Pine ``equity * 0.02`` / account-balance sizing. Because
    the source bracket re-anchors on each hour-16 close, the added ``hard_stop_loss_pct``
    (percent, not in the source) bounds the loss from the actual average entry. After a
    restart without bracket state the bracket is rebuilt from ``avg_px_open``; a net
    position without a strategy long position record is closed. Exits latch (cancel
    open orders, keep closing reduce-only) until flat with nothing pending.
    """

    def __init__(self, config: Hour16LongBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("profit_target_pct", "stop_loss_pct"):
            if not 0.0001 <= getattr(config, name) < 1.0:
                raise ValueError(f"{name} must be a fraction of at least 0.0001 and below 1")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        if not 0 <= int(config.entry_hour_utc) <= 23:
            raise ValueError("entry_hour_utc must be 0-23")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._entry_price: float | None = None
        self._take_profit_price: float | None = None
        self._stop_price: float | None = None
        self._exit_pending = False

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
        if not self._advance(bar, trade=True):
            return
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        exit_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            self._clear_bracket()
            if self._latch_exit(in_position) or exit_hit:
                return
            is_long = False

        if self._has_pending():
            return

        if self._hour_entry(bar):
            if is_long:
                self._set_bracket(close)
            elif self._enter(OrderSide.BUY, close):
                self._set_bracket(close)
                self._entry_price = close

    def _set_bracket(self, anchor: float) -> None:
        self._take_profit_price = anchor * (1.0 + float(self.config.profit_target_pct))
        self._stop_price = anchor * (1.0 - float(self.config.stop_loss_pct))

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not is_long or not positions:
            # Short or unrecorded net position on a long-only strategy: exit.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._take_profit_price is None or self._stop_price is None:
            # Restart without recorded bracket state: rebuild from the actual average entry.
            self._set_bracket(entry)
        pct = float(self.config.hard_stop_loss_pct)
        return (
            high >= self._take_profit_price
            or low <= self._stop_price
            or low * 100.0 <= entry * (100.0 - pct)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _hour_entry(self, bar: Bar) -> bool:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.hour == int(self.config.entry_hour_utc)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        return trade

    def _clear_bracket(self) -> None:
        self._entry_price = None
        self._take_profit_price = None
        self._stop_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_bracket()
        self._exit_pending = False
