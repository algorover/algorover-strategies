from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "ema-stack-rsi-prior-high-bracket-long"


class EmaStackRsiPriorHighBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    sma_slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 40.0
    price_band_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 25.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EmaStackRsiPriorHighBracketLong(Strategy):
    """EMA stack plus RSI filter long on prior-high breakout with percent brackets.

    FMZ index 3848 (Multi-Moving-Average-Cross-Trend-Following-RSI-Oscillation-Strategy.md).
    Long when EMA20>EMA50, SMA200 below both, RSI above threshold, price within 1% of EMA20/50,
    and ``close > high[1]``; exit at +25% / -10% from entry. Long-only per Pine entries.
    Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The percent stop fixed at entry is the loss exit; a bracket
    breach closes reduce-only and latches (cancel open orders, keep closing) until actually
    flat with nothing pending. A position found without bracket state (restart) gets its
    brackets rebuilt from ``avg_px_open``; one without a strategy position record is closed
    through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    bracket rebuild.
    """

    def __init__(self, config: EmaStackRsiPriorHighBracketLongConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_high: float | None = None
        self._take_profit_price = 0.0
        self._stop_price = 0.0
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_entry = self._advance(bar, trade=True)

        if is_long:
            if not self._bracket_ready():
                # Restart or lost state: rebuild the brackets from the actual average entry.
                self._rebuild_brackets()
            if (
                not self._bracket_ready()
                or high >= self._take_profit_price
                or low <= self._stop_price
            ):
                self._latch_exit(True)
            return

        if long_entry and self._is_flat():
            if self._enter(OrderSide.BUY, close):
                self._set_brackets(entry=close)

    def _set_brackets(self, *, entry: float) -> None:
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _bracket_ready(self) -> bool:
        return self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _rebuild_brackets(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if positions and float(positions[0].avg_px_open) > 0.0:
            self._set_brackets(entry=float(positions[0].avg_px_open))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_brackets()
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

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        prev_high = self._prev_high
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not all(
            x.initialized for x in (self._ema_fast, self._ema_slow, self._sma_slow, self._rsi)
        ):
            self._prev_high = bar.high.as_double()
            return False

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        sma_slow = float(self._sma_slow.value)
        rsi = float(self._rsi.value) * 100.0
        band = float(self.config.price_band_pct) / 100.0

        ema_ok = ema_fast > ema_slow and sma_slow < ema_fast and sma_slow < ema_slow
        near_ema = (
            ema_fast * (1.0 - band) <= close <= ema_fast * (1.0 + band)
        ) or (ema_slow * (1.0 - band) <= close <= ema_slow * (1.0 + band))
        rsi_ok = rsi > float(self.config.rsi_threshold)
        breakout = prev_high is not None and close > prev_high

        self._prev_high = bar.high.as_double()
        if not trade:
            return False
        return ema_ok and near_ema and rsi_ok and breakout

    def _clear_brackets(self) -> None:
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sma_slow.reset()
        self._rsi.reset()
        self._prev_high = None
        self._clear_brackets()
        self._exit_pending = False
