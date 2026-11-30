from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma18-noathigh-trail-long"


class Sma18NoathighTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 18
    stop_below_low_pct: PositiveFloat = 0.001
    trade_inside_bars: bool = False
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma18NoathighTrailLong(Strategy):
    """SMA18 no-all-time-high pattern long with trailing stop exits.

    FMZ index 3547 (基于移动平均线和日内模式的智能追踪止损策略-SMA-Based-Intelligent-Trailing-Stop-Strategy-with-Intraday-Pattern-Recognition.md).
    Executable Pine defaults: ``tradeabove=false``, ``trailingtwo=false``, all weekday filters on;
    long when ``noathigh`` and (``high >= high[1]`` or ``low <= low[1]``); exit at breakeven or
    prior low minus offset. Pine ``limit=low+offset*mintick`` approximated as same-bar market entry.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Long-only.
    Review 2026-08-14: trailing-stop refresh uses two independent Pine ``if`` blocks (second may override).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source breakeven/low trailing stop is re-anchored to the current bar before it is
    checked, so it cannot stop a steady loss; the added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar low breaches the percentage
    below the actual average entry (``avg_px_open``), then latches (cancel orders, keep
    closing) until flat with nothing pending. A position without a strategy record, or an
    unexpected short, is closed through the same latch.
    """

    def __init__(self, config: Sma18NoathighTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0001 <= config.stop_below_low_pct <= 0.5:
            raise ValueError("stop_below_low_pct must be between 0.0001 and 0.5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._highs: deque[float] = deque(maxlen=4)
        self._lows: deque[float] = deque(maxlen=2)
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

        entry_ok = self._advance(bar, trade=True)
        close = bar.close.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        avg_entry = self._entry_price() if in_position else None
        risk_exit = in_position and (
            is_short
            or avg_entry is None
            or low * 100.0 <= avg_entry * (100.0 - float(self.config.stop_loss_pct))
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
            self._stop_price = 0.0

        if is_long and avg_entry is not None:
            if close > avg_entry:
                self._stop_price = avg_entry
            if low > avg_entry or close < avg_entry:
                self._stop_price = low * (1.0 - float(self.config.stop_below_low_pct))
            if self._stop_price > 0.0 and low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_long = False

        if self._has_pending():
            return

        if entry_ok and not is_long:
            self._enter(OrderSide.BUY, close)
            self._stop_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._sma.update_raw(close)
        sma_now = float(self._sma.value) if self._sma.initialized else None
        self._highs.append(high)
        self._lows.append(low)

        entry_ok = False
        if (
            trade
            and self._sma.initialized
            and sma_now is not None
            and len(self._highs) >= 4
            and len(self._lows) >= 2
        ):
            highs = list(self._highs)
            lows = list(self._lows)
            noathigh = (
                highs[-1] < highs[-2]
                or highs[-3] < highs[-4]
                or highs[-2] < highs[-3]
                or (lows[-2] < sma_now and close > sma_now)
            )
            range_ok = (
                highs[-1] >= highs[-2]
                or low <= lows[-2]
                or self.config.trade_inside_bars
            )
            if noathigh and range_ok and self._weekday_allowed(bar):
                entry_ok = True
        return entry_ok

    def _weekday_allowed(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.weekday() in range(7)

    def _entry_price(self) -> float | None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._highs.clear()
        self._lows.clear()
        self._stop_price = 0.0
        self._exit_pending = False
