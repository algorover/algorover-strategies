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


STRATEGY_SLUG = "three-bearish-sma200-long"


class ThreeBearishSma200LongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bearish_bars: PositiveInt = 3
    exit_sma_period: PositiveInt = 10
    trend_sma_period: PositiveInt = 200
    take_profit_pct: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ThreeBearishSma200Long(Strategy):
    """Three consecutive lower closes above SMA200 with MA and percent exits.

    FMZ index 2978 — Dynamic-Take-Profit-and-Stop-Loss-Trading-Strategy-Based-on-Three-Consecutive-Bearish-Candles-and-Moving-Averages.md.
    Pine counts ``ta.change(close) < 0`` streaks, goes long above SMA200, closes on any
    SMA10 cross of close, and uses ``strategy.exit`` at percent brackets (preset 2.5% / 1.0%). Source
    daily timeframe mapped to 1-hour bars; unused Pine date filters omitted.

    Changelog:
    - 2026-08-12: Pine evaluates entry before close/exit; use elif so same-bar exit
      cannot immediately re-enter while the streak filter is still true.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source ``stop_loss_pct`` bracket (anchored to the entry-signal close) is the loss exit:
    a hit cancels open orders and latches reduce-only closes until flat with nothing
    pending. After a restart the brackets are rebuilt from the actual average entry; a
    position without a strategy record, or an unexpected short, is closed.
    """

    def __init__(self, config: ThreeBearishSma200LongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.trend_sma_period) + 2)
        self._bearish_streak = 0
        self._prev_close: float | None = None
        self._prev_above_exit_sma: bool | None = None
        self._bracket_entry = 0.0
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
        state = self._advance(bar)
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        risk_exit = in_position and not is_long  # long-only: an unexpected short is closed
        if is_long and self._bracket_entry <= 0.0:
            # Restart without local bracket state: rebuild from the actual average entry.
            entry = self._entry_price()
            if entry is None:
                risk_exit = True
            else:
                self._bracket_entry = entry
        if is_long and not risk_exit and self._stop_hit(close):
            risk_exit = True
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if state is None or self._has_pending():
            return
        _, _, entry_signal, sma_cross = state
        if is_long:
            if self._take_profit_hit(close) or sma_cross:
                self._flatten()
        elif entry_signal:
            self._enter(OrderSide.BUY, close)

    def _advance(
        self,
        bar: Bar,
    ) -> tuple[float, float, bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            if close < prev_close:
                self._bearish_streak += 1
            else:
                self._bearish_streak = 0
        self._prev_close = close
        self._closes.append(close)
        if len(self._closes) < int(self.config.trend_sma_period):
            return None
        closes = list(self._closes)
        sma200 = sum(closes[-int(self.config.trend_sma_period) :]) / float(
            self.config.trend_sma_period
        )
        exit_len = int(self.config.exit_sma_period)
        if len(closes) < exit_len:
            return None
        sma_exit = sum(closes[-exit_len:]) / float(exit_len)
        above_exit = close > sma_exit
        sma_cross = False
        if self._prev_above_exit_sma is not None:
            sma_cross = (
                self._prev_above_exit_sma and not above_exit
            ) or (not self._prev_above_exit_sma and above_exit)
        self._prev_above_exit_sma = above_exit
        entry_signal = (
            self._bearish_streak >= int(self.config.bearish_bars) and close > sma200
        )
        return close, sma200, entry_signal, sma_cross

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, close: float) -> bool:
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        entry = self._bracket_entry
        return entry > 0.0 and close * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _take_profit_hit(self, close: float) -> bool:
        entry = self._bracket_entry
        return entry > 0.0 and close * 100.0 >= entry * (100.0 + float(self.config.take_profit_pct))

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._bracket_entry = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._bracket_entry = 0.0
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        # Source brackets are anchored to the entry-signal close.
        self._bracket_entry = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._closes.clear()
        self._bearish_streak = 0
        self._prev_close = None
        self._prev_above_exit_sma = None
        self._bracket_entry = 0.0
        self._exit_pending = False
