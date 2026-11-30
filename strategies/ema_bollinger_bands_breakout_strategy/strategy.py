from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-bollinger-bands-breakout-strategy"


class EmaBollingerBandsBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the hourly EMA and Bollinger trigger strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 5
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 1.5
    target_points: PositiveFloat = 1000.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class EmaBollingerBandsBreakoutStrategy(Strategy):
    """Trade confirmed reversals after a complete bar forms outside the bands.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the legacy fixed 1-unit size maps to an
    order_fraction at the benchmark median price). Stop/target exits cancel open
    orders and close reduce-only, latching until flat with nothing pending. A
    position found without a recorded trade (restart/external, or an entry whose
    same-bar exit ran before its fill) has no trigger-bar stop to rebuild from
    ``avg_px_open`` and is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    unknown-position close.
    """

    def __init__(self, config: EmaBollingerBandsBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_multiplier)
        self._ema: float | None = None
        self._trigger_high: float | None = None
        self._trigger_low: float | None = None
        self._trigger_close: float | None = None
        self._in_trade = False
        self._is_long = False
        self._stop_loss: float | None = None
        self._target_price: float | None = None
        self._exit_pending = False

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_indicators(close)
        if not self.bollinger.initialized or self._ema is None:
            return

        in_position = self._in_position()
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._in_trade:
            self._manage_trade(high, low)
            return
        if in_position:
            # Position without a recorded trade (restart/external): close, never hold unprotected.
            self._latch_exit(True)
            return
        if self._has_pending():
            return

        consumed_trigger_high = self._trigger_high
        consumed_trigger_low = self._trigger_low
        trigger_high, trigger_low, trigger_close, direction = self._flat_bar_result(
            high=high,
            low=low,
            close=close,
            ema=self._ema,
            upper=self.bollinger.upper,
            lower=self.bollinger.lower,
            trigger_high=self._trigger_high,
            trigger_low=self._trigger_low,
            trigger_close=self._trigger_close,
        )
        self._trigger_high = trigger_high
        self._trigger_low = trigger_low
        self._trigger_close = trigger_close
        if direction == 0:
            return

        assert consumed_trigger_high is not None
        assert consumed_trigger_low is not None
        self._enter_trade(direction, close, consumed_trigger_high, consumed_trigger_low)
        self._manage_trade(high, low)

    def _update_indicators(self, close: float) -> None:
        """Update the source-compatible EMA and the close-only Bollinger Bands."""
        alpha = 2.0 / (self.config.ema_length + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
        self.bollinger.update_raw(close, close, close)

    @staticmethod
    def _flat_bar_result(
        *,
        high: float,
        low: float,
        close: float,
        ema: float,
        upper: float,
        lower: float,
        trigger_high: float | None,
        trigger_low: float | None,
        trigger_close: float | None,
    ) -> tuple[float | None, float | None, float | None, int]:
        """Return updated trigger prices and entry direction as -1, 0, or 1."""
        if low > ema and low > upper and high > upper:
            trigger_high, trigger_low, trigger_close = high, low, close
        elif high < ema and high < lower and low < lower:
            trigger_high, trigger_low, trigger_close = high, low, close

        if trigger_close is not None and trigger_low is not None:
            if close < trigger_close and low < trigger_low:
                return None, None, None, -1
        if trigger_close is not None and trigger_high is not None:
            if close > trigger_close and high > trigger_high:
                return None, None, None, 1
        return trigger_high, trigger_low, trigger_close, 0

    def _enter_trade(
        self,
        direction: int,
        close: float,
        trigger_high: float,
        trigger_low: float,
    ) -> None:
        """Store the fixed source exits and submit one market entry."""
        self._in_trade = True
        self._is_long = direction == 1
        if self._is_long:
            self._stop_loss = trigger_low
            self._target_price = close + self.config.target_points
            side = OrderSide.BUY
        else:
            self._stop_loss = trigger_high
            self._target_price = close - self.config.target_points
            side = OrderSide.SELL
        self._submit_market_order(side, close)

    def _manage_trade(self, high: float, low: float) -> None:
        """Close on the source stop-first ordering when either threshold is touched."""
        if not self._in_trade or self._stop_loss is None or self._target_price is None:
            return
        should_close = self._exit_reason(
            is_long=self._is_long,
            high=high,
            low=low,
            stop_loss=self._stop_loss,
            target_price=self._target_price,
        )
        if should_close is None:
            return
        self._in_trade = False
        self._stop_loss = None
        self._target_price = None
        self._latch_exit(self._in_position())

    @staticmethod
    def _exit_reason(
        *,
        is_long: bool,
        high: float,
        low: float,
        stop_loss: float,
        target_price: float,
    ) -> str | None:
        """Return stop, target, or None using the source's stop-first priority."""
        if is_long:
            if low <= stop_loss:
                return "stop"
            if high >= target_price:
                return "target"
        else:
            if high >= stop_loss:
                return "stop"
            if low <= target_price:
                return "target"
        return None

    def _submit_market_order(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size market order; a sizing rejection abandons the trade."""
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            self._in_trade = False
            self._stop_loss = None
            self._target_price = None
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._ema = None
        self._trigger_high = None
        self._trigger_low = None
        self._trigger_close = None
        self._in_trade = False
        self._is_long = False
        self._stop_loss = None
        self._target_price = None
        self._exit_pending = False
