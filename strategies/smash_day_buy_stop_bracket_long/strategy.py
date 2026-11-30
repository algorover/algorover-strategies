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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smash-day-buy-stop-bracket-long"


class SmashDayBuyStopBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 2
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmashDayBuyStopBracketLong(Strategy):
    """Smash-day buy-stop long with percent bracket exits.

    FMZ index 4780 (架构突破回测策略Architecture-Breakthrough-Backtesting-Strategy.md).
    Executable section only: long when ``close < low[1]`` and ``high[1] < high[lookback+1]``,
    buy-stop at signal-bar high; bracket SL from signal low and TP from signal high.
    In-chart parameter optimisation arrays are display-only and omitted.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): the buy-stop is a bar-close trigger followed by a
    market order (no resting venue order); opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (legacy
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source bracket (stop below the signal low, target above the signal high) is kept;
    bracket exits latch (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending. After a restart an open long without bracket state rebuilds the
    stop and target at the preset percentages from the actual average entry price
    (``avg_px_open``); a net position without a strategy position record or an
    unexpected short is closed.
    """

    def __init__(self, config: SmashDayBuyStopBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback) + 2
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._pending_stop: float | None = None
        self._signal_low = 0.0
        self._signal_high = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = is_short  # long-only strategy: an unexpected short is closed, never held
        if is_long and not self._exit_pending:
            if self._stop_price <= 0.0 and not self._rebuild_bracket():
                # Net position without a strategy position record: exit rather than hold unprotected.
                exit_now = True
            elif low <= self._stop_price or high >= self._take_profit_price:
                exit_now = True
        if self._exit_pending or exit_now:
            if exit_now:
                self._clear_bracket()
            if self._latch_exit(in_position):
                if signal:
                    self._arm(high, low)
                return
            is_long = False

        if not is_long and self._pending_stop is not None and high >= self._pending_stop:
            if not self._has_pending():
                self._enter_long(close)
                sl_pct = float(self.config.stop_loss_pct) / 100.0
                tp_pct = float(self.config.take_profit_pct) / 100.0
                self._stop_price = self._signal_low * (1.0 - sl_pct)
                self._take_profit_price = self._signal_high * (1.0 + tp_pct)
                self._pending_stop = None
                is_long = True

        if not is_long and signal:
            self._arm(high, low)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_low = self._lows[-1] if self._lows else None
        prev_high = self._highs[-1] if self._highs else None
        lookback = int(self.config.lookback)
        ref_high = self._highs[-(lookback + 1)] if len(self._highs) >= lookback + 1 else None

        signal = (
            prev_low is not None
            and prev_high is not None
            and ref_high is not None
            and close < prev_low
            and prev_high < ref_high
        )

        self._highs.append(high)
        self._lows.append(low)
        return signal

    def _arm(self, high: float, low: float) -> None:
        self._pending_stop = high
        self._signal_low = low
        self._signal_high = high

    def _rebuild_bracket(self) -> bool:
        """Rebuild stop and target at the preset percentages from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        return True

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_stop = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter_long(self, price: float) -> None:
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
        self._highs.clear()
        self._lows.clear()
        self._clear_bracket()
        self._signal_low = 0.0
        self._signal_high = 0.0
        self._exit_pending = False
