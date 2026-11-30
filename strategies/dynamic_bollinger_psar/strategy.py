from __future__ import annotations

from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-bollinger-psar"


class DynamicBollingerPsarStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the two-hour Bollinger breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_stddev: PositiveFloat = 2.0
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_max: PositiveFloat = 0.2
    body_ratio_min: PositiveFloat = 0.33
    risk_reward_ratio: PositiveFloat = 3.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DynamicBollingerPsarStrategy(Strategy):
    """Trade close breakouts during the source's fixed GMT-5 session.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source's signal-bar stop and 1:R target are the loss
    and profit exits: a completed bar touching either closes reduce-only and latches
    (cancel open orders, keep closing) until flat with nothing pending. An opposite
    signal closes reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. Trade state is set only when an
    entry order is actually submitted. After a restart the signal-bar stop is unknown,
    so an open position without trade state or a strategy record is latch-closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (legacy fixed 1 BTC mapped to
    order_fraction), close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicBollingerPsarStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_stddev)
        self._in_trade = False
        self._direction = 0
        self._stop_loss: float | None = None
        self._take_profit: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicator(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_indicator(close)
        # Restart safety, before warmup and signal gates: the signal-bar stop cannot be
        # rebuilt, so an untracked position (no trade state or no strategy record) is
        # closed through the exit latch.
        if (self._exit_pending or self._untracked_position()) and self._latch_exit():
            return
        if not self.bollinger.initialized:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        # Existing exits are evaluated before signals created at this bar close.
        if self._exit_pending or self._manage_trade(high, low):
            if self._latch_exit():
                return
        direction = self._entry_direction(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            upper=self.bollinger.upper,
            lower=self.bollinger.lower,
            body_ratio_min=self.config.body_ratio_min,
            in_session=self._is_session_timestamp(bar.ts_event),
        )
        if direction == 0:
            return

        if not self._in_trade:
            if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
                return
            if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
                return

        stop_loss, take_profit = self._exit_prices(
            direction=direction,
            close=close,
            high=high,
            low=low,
            risk_reward_ratio=self.config.risk_reward_ratio,
        )
        self._apply_signal(direction, stop_loss, take_profit, close)

    def _update_indicator(self, close: float) -> None:
        """Update close-only Bollinger Bands with the source bar close."""
        self.bollinger.update_raw(close, close, close)

    @staticmethod
    def _entry_direction(
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        upper: float,
        lower: float,
        body_ratio_min: float,
        in_session: bool,
    ) -> int:
        """Return -1, 0, or 1 for the source short, flat, or long signal."""
        total_length = high - low
        if not in_session or total_length <= 0.0:
            return 0
        body_ratio = abs(close - open_price) / total_length
        if body_ratio < body_ratio_min:
            return 0
        if close > upper:
            return 1
        if close < lower:
            return -1
        return 0

    @staticmethod
    def _is_session_timestamp(timestamp_ns: int) -> bool:
        """Return whether a bar timestamp is within 07:30-16:00 at GMT-5."""
        utc_time = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=UTC)
        local_time = utc_time - timedelta(hours=5)
        minute_of_day = local_time.hour * 60 + local_time.minute
        return 7 * 60 + 30 <= minute_of_day <= 16 * 60

    @staticmethod
    def _exit_prices(
        *,
        direction: int,
        close: float,
        high: float,
        low: float,
        risk_reward_ratio: float,
    ) -> tuple[float, float]:
        """Return the fixed stop and target derived from the signal bar."""
        if direction == 1:
            stop_loss = low
            take_profit = close + risk_reward_ratio * (close - stop_loss)
        else:
            stop_loss = high
            take_profit = close - risk_reward_ratio * (stop_loss - close)
        return stop_loss, take_profit

    def _apply_signal(
        self, direction: int, stop_loss: float, take_profit: float, close: float,
    ) -> None:
        """Refresh same-side exits, defer a reversal, or submit a new market entry."""
        assert self.instrument is not None
        if self._in_trade and direction == self._direction:
            self._stop_loss = stop_loss
            self._take_profit = take_profit
            return
        if self._has_pending():
            return
        if self._in_trade or not self._is_flat():
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, stop_loss, take_profit, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(direction, stop_loss, take_profit, close)

    def _enter(self, direction: int, stop_loss: float, take_profit: float, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._in_trade = True
        self._direction = direction
        self._stop_loss = stop_loss
        self._take_profit = take_profit

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            # The tracked trade ended (exit, reversal close or external close).
            self._clear_trade()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _manage_trade(self, high: float, low: float) -> bool:
        """Return True when the prior stop or target is touched."""
        if not self._in_trade or self._stop_loss is None or self._take_profit is None:
            return False
        reason = self._exit_reason(
            direction=self._direction,
            high=high,
            low=low,
            stop_loss=self._stop_loss,
            take_profit=self._take_profit,
        )
        return reason is not None

    def _untracked_position(self) -> bool:
        if self._is_flat():
            return False
        if not self._in_trade or self._stop_loss is None or self._take_profit is None:
            return True
        return not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_trade()
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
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

    @staticmethod
    def _exit_reason(
        *,
        direction: int,
        high: float,
        low: float,
        stop_loss: float,
        take_profit: float,
    ) -> str | None:
        """Return stop, target, or None with deterministic stop-first ordering."""
        if direction == 1:
            if low <= stop_loss:
                return "stop"
            if high >= take_profit:
                return "target"
        else:
            if high >= stop_loss:
                return "stop"
            if low <= take_profit:
                return "target"
        return None

    def _clear_trade(self) -> None:
        self._in_trade = False
        self._direction = 0
        self._stop_loss = None
        self._take_profit = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._clear_trade()
        self._exit_pending = False
        self._deferred_entry = None
