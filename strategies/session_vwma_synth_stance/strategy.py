from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from zoneinfo import ZoneInfo

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "session-vwma-synth-stance"
MAX_SAME_SIDE_LEGS = 2


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class SessionVwmaSynthStanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwma_length: PositiveInt = 55
    session_end_hour: PositiveInt = 15
    session_end_minute: PositiveInt = 29
    session_timezone: str = "UTC"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.25


class SessionVwmaSynthStance(Strategy):
    """Session-reset VWMA transition stance with forced session-end flat.

    FMZ index 3038 (Session-VWMA-Based-Intraday-Synthetic-Options-Strategy-...md).
    Daily-reset VWMA; bull when ``low > vwma`` (first bar), bear when
    ``high < vwma``. Flips short→long / long→short; pyramids same side only after
    ``hasExited``. Forced flat at 15:29 exchange time (synthetic options → perp
    long/short). Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    ``notional_fraction`` replaces Pine 10% equity default. Changelog 2026-08-13:
    session day reset and 15:29 flat use exchange timezone (UTC on Binance), not
    Asia/Kolkata — Pine ``time("D")`` / ``hour`` follow syminfo timezone.
    Changelog 2026-08-13: replace nonexistent ``portfolio.is_net_position`` with
    ``is_net_long or is_net_short``.

    Changelog 2026-09-26: Strategy Refactor V3. The former ``notional_fraction`` of
    account balance is a managed ``order_fraction`` of ``initial_capital x leverage``
    sized through the shared capital-fraction decision with the Runtime exposure
    snapshot. The source ``hasExited`` gate plus the forced session-end flat bound the
    same-side legs at two (one opened after the session end, one added in the next
    session); ``order_fraction x 2`` must fit the exposure envelope, and the bar interval
    must reach the session-end minute so the forced flat actually fires. A flip first
    closes reduce-only and opens only from ``on_position_closed`` once flat with nothing
    pending. Added ``stop_loss_pct`` loss exit from the actual average fill on completed
    bars; it (or a position without an average entry, e.g. after a restart) cancels open
    orders and latches reduce-only closes until flat, with no entry on that path.
    """

    def __init__(self, config: SessionVwmaSynthStanceConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_SAME_SIDE_LEGS > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 2 same-side legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not (0 <= int(config.session_end_hour) <= 23 and 0 <= int(config.session_end_minute) <= 59):
            raise ValueError("session end must be a valid time of day")
        step_minutes = config.bar_type.spec.timedelta.total_seconds() / 60.0
        session_end = int(config.session_end_hour) * 60 + int(config.session_end_minute)
        if step_minutes < 1.0 or step_minutes != int(step_minutes) or session_end % int(step_minutes) != 0:
            raise ValueError("bar interval must reach the session-end minute (forced flat bounds the legs)")
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tz = ZoneInfo(config.session_timezone)
        self._session_closes: deque[float] = deque()
        self._session_volumes: deque[float] = deque()
        self._bars_since_session = 0
        self._session_date: datetime | None = None
        self._prev_bull = False
        self._prev_bear = False
        self._has_exited = True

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        local_time = bar_time.astimezone(self._tz)

        if self._is_session_end(local_time):
            if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
                self.config.instrument_id
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._has_exited = True

        vwma, bull_signal, bear_signal, new_session = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            if self._latch_exit(side != 0):
                return
        if vwma is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if not is_long and not is_short:
            self._has_exited = True

        allow_entry = self._has_exited or new_session
        close = bar.close.as_double()

        if bull_signal and allow_entry:
            self._signal_entry(1, close, is_long=is_long, is_short=is_short)
            self._has_exited = False
        elif bear_signal and allow_entry:
            self._signal_entry(-1, close, is_long=is_long, is_short=is_short)
            self._has_exited = False

    def _advance(self, bar: Bar) -> tuple[float | None, bool, bool, bool]:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        local_date = bar_time.astimezone(self._tz).date()
        new_session = self._session_date is None or local_date != self._session_date
        if new_session:
            self._session_date = local_date
            self._session_closes.clear()
            self._session_volumes.clear()
            self._bars_since_session = 0
            self._has_exited = True

        close = bar.close.as_double()
        volume = bar.volume.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()

        self._session_closes.append(close)
        self._session_volumes.append(volume)
        self._bars_since_session += 1

        length = int(self.config.vwma_length)
        bs_nd = self._bars_since_session - 1
        v_len = max(1, bs_nd if bs_nd < length else length)
        closes = list(self._session_closes)[-v_len:]
        volumes = list(self._session_volumes)[-v_len:]
        vol_sum = sum(volumes)
        vwma = sum(c * v for c, v in zip(closes, volumes, strict=True)) / vol_sum if vol_sum > 0 else None

        bull_cond = vwma is not None and low > vwma
        bear_cond = vwma is not None and high < vwma
        bull_signal = bull_cond and not self._prev_bull
        bear_signal = bear_cond and not self._prev_bear
        self._prev_bull = bull_cond
        self._prev_bear = bear_cond
        return vwma, bull_signal, bear_signal, new_session

    def _is_session_end(self, local_time: datetime) -> bool:
        return (
            local_time.hour == int(self.config.session_end_hour)
            and local_time.minute == int(self.config.session_end_minute)
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _signal_entry(self, target: int, price: float, *, is_long: bool, is_short: bool) -> None:
        """Open, add a same-side leg, or flip (close first, open once flat)."""
        if (target == 1 and is_short) or (target == -1 and is_long):
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open(target, price)

    def _open(self, target: int, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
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

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._session_closes.clear()
        self._session_volumes.clear()
        self._bars_since_session = 0
        self._session_date = None
        self._prev_bull = False
        self._prev_bear = False
        self._has_exited = True
        self._exit_pending = False
        self._deferred_entry = None
