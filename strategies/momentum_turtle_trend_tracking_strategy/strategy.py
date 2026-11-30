from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-turtle-trend-tracking-strategy"


class MomentumTurtleTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_length: PositiveInt = 30
    percent_change: PositiveFloat = 7.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 5000.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumTurtleTrendTracking(Strategy):
    """Trade daily Heikin-Ashi direction when hourly ROC momentum is strong.

    The FMZ source requests daily synthetic candles from an hourly chart. This
    implementation finalizes each UTC daily candle without look-ahead and keeps
    its Heikin-Ashi direction active throughout the following hourly session.
    The return value of ``_advance_values`` is ``(long_active, short_active)``.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    100% of equity maps to leverage 1 x order_fraction 1.0 with a 1.0 envelope,
    so entries are rejected while current equity is below initial_capital). An
    opposite signal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The percent stop and
    target are measured from the actual average entry price; a stop/target exit
    is a persistent latch (cancel open orders, keep closing until flat, no entry
    meanwhile). A net position without a strategy position record is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, guarded
    close-then-open reversal and exit latch.
    """

    def __init__(self, config: MomentumTurtleTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: list[float] = []
        self._ema_roc: float | None = None
        self._day_key: int | None = None
        self._day_open = 0.0
        self._day_high = 0.0
        self._day_low = 0.0
        self._day_close = 0.0
        self._ha_open: float | None = None
        self._ha_close: float | None = None
        self._last_close: float | None = None
        self._pending_side: OrderSide | None = None
        self._stopping = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_active, short_active = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(in_position):
            return
        if self._has_pending():
            return

        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        position = positions[0] if positions else None
        if position is None and in_position:
            # Net position without a strategy position record: exit, never hold unprotected.
            self._latch_exit(True)
            return
        if position is not None:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            opposite = (is_long and short_active) or (not is_long and long_active)
            risk_exit = self._risk_exit_required(
                bar=bar,
                is_long=is_long,
                entry_price=float(position.avg_px_open),
            )
            if risk_exit:
                self._latch_exit(True)
            elif opposite:
                # Close first; the new side opens only once flat with nothing pending.
                self._pending_side = OrderSide.SELL if is_long else OrderSide.BUY
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        close = bar.close.as_double()
        if long_active:
            self._enter(OrderSide.BUY, close)
        elif short_active:
            self._enter(OrderSide.SELL, close)

    def _advance_values(
        self,
        day_key: int,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool]:
        """Advance hourly and daily state, then return active trade directions."""
        if self._day_key is None:
            self._start_day(day_key, open_price, high, low, close)
        elif day_key != self._day_key:
            self._finalize_day()
            self._start_day(day_key, open_price, high, low, close)
        else:
            self._day_high = max(self._day_high, high)
            self._day_low = min(self._day_low, low)
            self._day_close = close

        roc_length = int(self.config.roc_length)
        self._closes.append(close)
        if len(self._closes) > roc_length + 1:
            del self._closes[0]
        if len(self._closes) == roc_length + 1:
            previous = self._closes[0]
            roc = 100.0 * (close - previous) / previous
            ema_length = max(1, roc_length // 2)
            alpha = 2.0 / (ema_length + 1.0)
            if self._ema_roc is None:
                self._ema_roc = roc
            else:
                self._ema_roc = alpha * roc + (1.0 - alpha) * self._ema_roc

        self._last_close = close
        if self._ema_roc is None or self._ha_open is None or self._ha_close is None:
            return False, False
        moving = abs(self._ema_roc) > float(self.config.percent_change) / 2.0
        return moving and self._ha_open < self._ha_close, moving and self._ha_open > self._ha_close

    def _start_day(
        self,
        day_key: int,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> None:
        self._day_key = day_key
        self._day_open = open_price
        self._day_high = high
        self._day_low = low
        self._day_close = close

    def _finalize_day(self) -> None:
        raw_close = (
            self._day_open + self._day_high + self._day_low + self._day_close
        ) / 4.0
        if self._ha_open is None or self._ha_close is None:
            synthetic_open = (self._day_open + self._day_close) / 2.0
        else:
            synthetic_open = (self._ha_open + self._ha_close) / 2.0
        self._ha_open = synthetic_open
        self._ha_close = raw_close

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        day_key = int(bar.ts_event // 86_400_000_000_000)
        return self._advance_values(
            day_key=day_key,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _risk_exit_required(self, bar: Bar, is_long: bool, entry_price: float) -> bool:
        return self._risk_exit_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            is_long=is_long,
            entry_price=entry_price,
        )

    def _risk_exit_values(
        self,
        high: float,
        low: float,
        is_long: bool,
        entry_price: float,
    ) -> bool:
        """Return whether a bar touches the source percentage stop or target.

        Compared scaled by 100 to avoid float boundary misses.
        """
        stop_pct = float(self.config.stop_loss_pct)
        take_pct = float(self.config.take_profit_pct)
        if is_long:
            return (low * 100.0 <= entry_price * (100.0 - stop_pct)
                    or high * 100.0 >= entry_price * (100.0 + take_pct))
        return (high * 100.0 >= entry_price * (100.0 + stop_pct)
                or low * 100.0 <= entry_price * (100.0 - take_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_side = None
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._stopping or self._pending_side is None or self._last_close is None:
            return
        side = self._pending_side
        self._pending_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._last_close)

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema_roc = None
        self._day_key = None
        self._ha_open = None
        self._ha_close = None
        self._last_close = None
        self._pending_side = None
        self._stopping = False
        self._exit_pending = False
