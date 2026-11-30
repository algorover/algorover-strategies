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


STRATEGY_SLUG = "hourly-open-gap-tp-long"


def buy_gap_signal(*, open_price: float, prev_close: float, is_flat: bool) -> bool:
    """Mirror Pine ``buyCondition`` from FMZ index 4399."""
    return is_flat and open_price > prev_close


def take_profit_hit(*, close: float, avg_price: float, take_profit_pct: float) -> bool:
    """Return whether close reached the fixed percentage take-profit."""
    if avg_price <= 0.0:
        return False
    target = avg_price * (1.0 + take_profit_pct / 100.0)
    return close >= target


class HourlyOpenGapTpLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HourlyOpenGapTpLong(Strategy):
    """Hourly open above prior close with fixed take-profit long.

    FMZ index 4399 (小时周期价格开口策略追踪开盘与收盘价差的智能对比量化交易系统).
    Pine on ``1h``: enter long when ``open > close[1]`` and flat; exit when
    ``close >= avg * 1.03``. No stop-loss in source.

    Changelog:
    - 2026-08-19: evaluate take-profit before pending gate; allow same-bar TP
      after entry to match Pine ``entry`` then ``close`` order.
    - 2026-08-19: use ``is_net_long`` / ``positions_open`` for avg price; ``net_position``
      returns quantity not Position (AttributeError crash).
    - 2026-09-26: Strategy Refactor V3 — the shared managed capital-fraction decision
      with the Runtime exposure snapshot replaces Pine 100% equity / account-balance
      sizing; the added ``stop_loss_pct`` (not in the source) closes when a completed
      bar low breaches that distance below the actual average entry (so it also covers
      a restart); a short or unrecorded net position is closed. Stop exits latch
      (cancel open orders, keep closing reduce-only) until flat with nothing pending.
    """

    def __init__(self, config: HourlyOpenGapTpLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        self._prev_close = close
        if not trade or prev_close is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False

        if is_long:
            avg_price = self._avg_entry_price()
            if avg_price is not None and take_profit_hit(
                close=close,
                avg_price=avg_price,
                take_profit_pct=float(self.config.take_profit_pct),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self._has_pending():
            return

        if buy_gap_signal(open_price=open_price, prev_close=prev_close, is_flat=not is_long):
            self._enter_long(close)
            avg_price = self._avg_entry_price()
            if avg_price is not None and take_profit_hit(
                close=close,
                avg_price=avg_price,
                take_profit_pct=float(self.config.take_profit_pct),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        entry = self._avg_entry_price()
        if not is_long or entry is None or entry <= 0.0:
            # Short or unrecorded net position on a long-only strategy: exit.
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _avg_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._exit_pending = False
