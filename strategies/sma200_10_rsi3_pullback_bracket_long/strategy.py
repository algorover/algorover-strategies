from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma200-10-rsi3-pullback-bracket-long"


class Sma20010Rsi3PullbackBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_ma_length: PositiveInt = 200
    short_ma_length: PositiveInt = 10
    rsi_length: PositiveInt = 3
    rsi_oversold: PositiveFloat = 0.30
    stop_loss_pct: PositiveFloat = 0.05
    take_profit_pct: PositiveFloat = 0.20
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma20010Rsi3PullbackBracketLong(Strategy):
    """SMA200 trend pullback long with RSI(3) filter and percent brackets.

    FMZ index 5017 (Moving-Average-Pullback-Trading-Strategy.md). Long when
    ``close > SMA200``, ``close < SMA10``, and ``RSI(3) < 30`` (Nautilus RSI
    scale 0–1). Brackets at 5% stop / 20% take-profit; also flat when
    ``close > SMA10`` and ``close < low[1]``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; SMA200 may not initialize within 90-day backtest.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source 5% stop / 20% take-profit are measured from the actual average fill
    (``avg_px_open``) instead of the signal close, so they survive a restart; a bracket
    hit latches (cancel orders, keep closing reduce-only) until flat with nothing
    pending. A position without a strategy record, or an unexpected short, is closed
    through the same latch.
    """

    def __init__(self, config: Sma20010Rsi3PullbackBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        if config.take_profit_pct < 0.001:
            raise ValueError("take_profit_pct must be at least 0.001")
        if config.long_ma_length <= config.short_ma_length:
            raise ValueError("long_ma_length must exceed short_ma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._long_ma = SimpleMovingAverage(int(config.long_ma_length))
        self._short_ma = SimpleMovingAverage(int(config.short_ma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_low: float | None = None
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        bracket_hit = in_position and (is_short or self._bracket_hit(high, low))

        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return

        if self._has_pending():
            return

        if signals["enter"] and not is_long:
            self._enter(close)
        elif is_long and signals["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_low = self._prev_low

        self._long_ma.update_raw(close)
        self._short_ma.update_raw(close)
        self._rsi.update_raw(close)
        if not (self._long_ma.initialized and self._short_ma.initialized and self._rsi.initialized):
            self._prev_low = low
            return None

        long_ma = float(self._long_ma.value)
        short_ma = float(self._short_ma.value)
        rsi = float(self._rsi.value)

        enter = exit_sig = False
        if trade:
            enter = (
                close > long_ma
                and close < short_ma
                and rsi < float(self.config.rsi_oversold)
            )
            if prev_low is not None:
                exit_sig = close > short_ma and close < prev_low

        self._prev_low = low
        if not trade:
            return None
        return {"enter": enter, "exit": exit_sig}

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _bracket_hit(self, high: float, low: float) -> bool:
        """Source percent stop/take-profit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        stop = entry * (1.0 - float(self.config.stop_loss_pct))
        take_profit = entry * (1.0 + float(self.config.take_profit_pct))
        return low <= stop or high >= take_profit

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

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._long_ma.reset()
        self._short_ma.reset()
        self._rsi.reset()
        self._prev_low = None
        self._exit_pending = False
