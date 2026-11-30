from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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

STRATEGY_SLUG = "mtf-htf-open-cross-timing-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfHtfOpenCrossTimingLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfHtfOpenCrossTimingLong(Strategy):
    """Long-only timing of 2h bullish vs bearish open/close crosses.

    FMZ index 4046 (Trading-Strategy-Based-on-Multiple-Time-Frame-EMA-Breakthrough-and-K-line-Pattern-Combination.md).
    Executable Pine ``period: 1d`` opens long when the most recent 120-minute (2h) close>open cross
    is newer than the latest close<open cross; closes when bearish cross is newer. EMA/Hull/SR
    blocks in source are plot-only and omitted.     Source Period 120m → ``2-HOUR`` HTF feed.
    2026-08-18: entry/exit use ``crossover(last_long,last_short)`` events, not stale state.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    The source has no loss exit, so ``stop_loss_pct`` from the actual average fill
    (``avg_px_open``) is checked on every completed signal bar (also after a restart); it
    cancels open orders and latches reduce-only closes until actually flat with nothing
    pending. A long without a strategy position record, or an unexpected short, is closed.
    """

    def __init__(self, config: MtfHtfOpenCrossTimingLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._last_long_ts = 0
        self._last_short_ts = 0
        self._prev_long_ts = 0
        self._prev_short_ts = 0
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data, trade=False)
        elif data.bar_type == self.signal_bar_type:
            self._evaluate_signal(trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar, trade=True)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        long_sig, short_sig = self._evaluate_signal(trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        # Long-only: an unexpected short is closed rather than held.
        risk_hit = is_short or (is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False

        if short_sig == -1 and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False

        if long_sig == 1 and not is_long and not self._has_pending():
            self._enter(bar.close.as_double())

    def _advance_htf(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        prev_close = self._prev_close
        prev_open = self._prev_open
        ts = int(bar.ts_event)

        if prev_close is not None and prev_open is not None:
            long_cross = prev_close <= prev_open and close > open_
            short_cross = prev_close >= prev_open and close < open_
            if long_cross:
                self._last_long_ts = ts
            if short_cross:
                self._last_short_ts = ts

        self._prev_close = close
        self._prev_open = open_

        if trade:
            self._evaluate_signal(trade=False)

    def _evaluate_signal(self, *, trade: bool) -> tuple[int, int]:
        long_cross = (
            self._last_long_ts > self._last_short_ts
            and self._prev_long_ts <= self._prev_short_ts
        )
        short_cross = (
            self._last_short_ts > self._last_long_ts
            and self._prev_short_ts <= self._prev_long_ts
        )
        long_sig = 1 if long_cross else -1
        short_sig = -1 if short_cross else 1
        self._prev_long_ts, self._prev_short_ts = self._last_long_ts, self._last_short_ts
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._last_long_ts = 0
        self._last_short_ts = 0
        self._prev_long_ts = 0
        self._prev_short_ts = 0
        self._prev_close = None
        self._prev_open = None
        self._exit_pending = False
