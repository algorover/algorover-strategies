from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import NonNegativeInt, PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "open-drive-range-expand-flip"

_LONDON = ZoneInfo("Europe/London")


class OpenDriveRangeExpandFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_lookback: PositiveInt = 1
    open_threshold: PositiveFloat = 0.15
    close_threshold: PositiveFloat = 0.15
    exit_bars: NonNegativeInt = 0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OpenDriveRangeExpandFlip(Strategy):
    """London cash-open drive: extreme open/close plus prior-range expansion.

    FMZ index 4563 (开盘驱动策略Open-Drive-Strategy.md). Executable Pine: long when
    open-near-low, close-near-high, range expands vs prior ``highest/lowest`` window,
    and bar open is in GB 0700-0715 / 0800-0815 / 1300-1315 / 1430-1445; short
    symmetric. Exit ``limit=close`` after ``barssince > 3``. Source ``period: 10m``
    is not on the Binance kline list → ``1-HOUR-LAST-EXTERNAL``. C1 rescale:
    lookback 5 → 1, ``barssince`` threshold 3 → ``exit_bars=0`` (``>0`` on
    hourly). Hourly bars cannot open at 14:30 so that window is dropped.
    Plot-only SMA3 / one-time-frame / unused ``bs``/``ss`` omitted. Pine qty
    2 replaced by ``order_fraction``.

    Changelog:
    - 2026-08-19: ``exit_bars`` 1→0 — C1 ``round(3*10/60)=0`` for Pine
      ``barssince(OD)>3`` after 10m→1h remap (was one bar too late).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    exits only by bar count, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: OpenDriveRangeExpandFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        lookback = int(config.range_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._prev_fbhi: float | None = None
        self._prev_fbr: float | None = None
        self._bars_since_up = 10**9
        self._bars_since_down = 10**9
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        od_up, od_down, exit_long, exit_short = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        close = bar.close.as_double()
        trade_id = self.config.instrument_id

        if is_long and exit_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if is_short and exit_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return
        if od_up and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif od_down and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _in_session(self, bar: Bar) -> bool:
        close_dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        open_dt = close_dt - timedelta(hours=1)
        london = open_dt.astimezone(_LONDON)
        hm = london.hour * 100 + london.minute
        return hm in (700, 800, 1300)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        lookback = int(self.config.range_lookback)
        self._highs.append(high)
        self._lows.append(low)
        od_up = od_down = False
        if len(self._highs) >= lookback:
            fbhi = max(self._highs)
            fblo = min(self._lows)
            fbr = fbhi - fblo
            bar_range = high - low
            range_ex_up = (
                self._prev_fbhi is not None
                and self._prev_fbr is not None
                and high >= self._prev_fbhi + self._prev_fbr
            )
            prev_fblo = (
                None
                if self._prev_fbhi is None or self._prev_fbr is None
                else self._prev_fbhi - self._prev_fbr
            )
            range_ex_down = (
                prev_fblo is not None
                and self._prev_fbr is not None
                and low <= prev_fblo - self._prev_fbr
            )
            in_session = self._in_session(bar)
            open_at_low = (
                close > open_
                and bar_range > 0.0
                and (open_ - low) / bar_range < float(self.config.open_threshold)
            )
            close_at_high = (
                close > open_
                and bar_range > 0.0
                and (high - close) / bar_range < float(self.config.close_threshold)
            )
            open_at_high = (
                close < open_
                and bar_range > 0.0
                and (high - open_) / bar_range < float(self.config.open_threshold)
            )
            close_at_low = (
                close < open_
                and bar_range > 0.0
                and (close - low) / bar_range < float(self.config.close_threshold)
            )
            if trade and in_session:
                od_up = open_at_low and close_at_high and range_ex_up
                od_down = open_at_high and close_at_low and range_ex_down
            self._prev_fbhi = fbhi
            self._prev_fbr = fbr

        if od_up:
            self._bars_since_up = 0
        else:
            self._bars_since_up += 1
        if od_down:
            self._bars_since_down = 0
        else:
            self._bars_since_down += 1

        exit_long = self._bars_since_up > int(self.config.exit_bars)
        exit_short = self._bars_since_down > int(self.config.exit_bars)
        return od_up, od_down, exit_long, exit_short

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_fbhi = None
        self._prev_fbr = None
        self._bars_since_up = 10**9
        self._bars_since_down = 10**9
        self._exit_pending = False
        self._deferred_entry = None
