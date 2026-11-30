from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-ema200-pct-bracket-long"


class _PineSupertrendBands:
    """Pine supertrend from FMZ 4243 (hl2 bands, direction from close vs line)."""

    def __init__(self, factor: float) -> None:
        self._factor = factor
        self.supertrend: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float, atr: float) -> None:
        hl2 = (high + low) / 2.0
        upperband = hl2 + self._factor * atr
        lowerband = hl2 - self._factor * atr
        if self.supertrend is None:
            self.supertrend = lowerband
            self.direction = 1
            return
        prev_st = self.supertrend
        if self.direction == 1:
            self.supertrend = upperband if close < prev_st else max(prev_st, lowerband)
        else:
            self.supertrend = lowerband if close > prev_st else min(prev_st, upperband)
        self.direction = 1 if close > self.supertrend else -1


class SupertrendEma200PctBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    atr_factor: PositiveFloat = 3.0
    ema_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendEma200PctBracketLong(Strategy):
    """SuperTrend plus EMA200 long with percentage stop and take profit.

    FMZ index 4243 (Multi-Indicator-Trend-Following-Strategy-Integrating-SuperTrend-EMA-and-Risk-Management.md).
    Long when SuperTrend direction is bullish and close above EMA200; exit on bearish
    direction with close below EMA200 or bracket touch. Entry brackets at 1% stop and 5%
    take profit from signal close. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source percentage bracket stop is the loss exit; after a restart without bracket
    state it is rebuilt from the actual average entry, and a net long without a strategy
    position record (or an unexpected short) is closed. Every bracket exit cancels open
    orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SupertrendEma200PctBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_pct <= 0.99:
            raise ValueError("stop_loss_pct must be between 0.0001 and 0.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._supertrend = _PineSupertrendBands(float(config.atr_factor))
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long and self._stop_price <= 0.0:
            # Restart without bracket state: rebuild it from the actual average entry.
            entry = self._fill_price()
            if entry is not None:
                self._set_brackets(entry)
        bracket_hit = is_long and (
            self._stop_price <= 0.0
            or low <= self._stop_price
            or high >= self._take_profit_price
        )
        signals = self._advance(bar, trade=True)
        # Long-only: an unexpected short is closed, never held.
        if self._exit_pending or bracket_hit or is_short:
            self._reset_brackets()
            if self._latch_exit(is_long or is_short):
                return
            is_long = False

        if signals is None or self._has_pending():
            return
        long_entry, exit_signal = signals
        close = bar.close.as_double()
        if is_long and exit_signal:
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            return
        if long_entry and not is_long and self._enter(OrderSide.BUY, close):
            self._set_brackets(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        self._ema.update_raw(close)
        if not (self._atr.initialized and self._ema.initialized):
            return None
        self._supertrend.update(high, low, close, float(self._atr.value))
        if self._supertrend.supertrend is None:
            return None
        long_entry = self._supertrend.direction == 1 and close > float(self._ema.value)
        exit_signal = self._supertrend.direction == -1 and close < float(self._ema.value)
        if not trade:
            return None
        return long_entry, exit_signal

    def _set_brackets(self, entry: float) -> None:
        self._stop_price = entry * (1.0 - self.config.stop_loss_pct)
        self._take_profit_price = entry * (1.0 + self.config.take_profit_pct)

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _fill_price(self) -> float | None:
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._atr.reset()
        self._ema.reset()
        self._supertrend = _PineSupertrendBands(float(self.config.atr_factor))
        self._reset_brackets()
        self._exit_pending = False
