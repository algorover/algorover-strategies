from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwap-trading-strategy"


def _session_minutes(value: str) -> tuple[int, int]:
    """Return inclusive start and exclusive end minutes for an HHMM-HHMM session."""
    try:
        start_text, end_text = value.split("-", maxsplit=1)
        if len(start_text) != 4 or len(end_text) != 4:
            raise ValueError
        start = int(start_text[:2]) * 60 + int(start_text[2:])
        end = int(end_text[:2]) * 60 + int(end_text[2:])
    except (TypeError, ValueError) as exc:
        raise ValueError("session must use HHMM-HHMM format") from exc
    if not 0 <= start < 24 * 60 or not 0 <= end <= 24 * 60 or start == end:
        raise ValueError("session contains an invalid time range")
    return start, end


def _in_session(bar_open: datetime, session: str) -> bool:
    """Match Pine session membership using the bar opening time in UTC."""
    start, end = _session_minutes(session)
    minute = bar_open.hour * 60 + bar_open.minute
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end


@dataclass(frozen=True)
class _SignalInputs:
    open: float
    close: float
    volume: float
    previous_volume: float | None
    ema: float
    vwap: float
    previous_close: float | None
    previous_ema: float | None
    previous_vwap: float | None
    entry_allowed: bool
    exit_time: bool
    position_side: int
    entry_price: float | None
    stop_loss_points: float
    target_points: float


def _signal_action(inputs: _SignalInputs) -> str | None:
    """Return one bar-close action: enter_long, enter_short, exit, or reverse."""
    volume_rises = (
        inputs.previous_volume is not None and inputs.volume > inputs.previous_volume
    )
    enter_long = (
        inputs.entry_allowed
        and volume_rises
        and inputs.close > inputs.open
        and inputs.close > inputs.ema
        and inputs.close > inputs.vwap
    )
    enter_short = (
        inputs.entry_allowed
        and volume_rises
        and inputs.open > inputs.close
        and inputs.close < inputs.ema
        and inputs.close < inputs.vwap
    )

    cross_under_vwap = (
        inputs.previous_close is not None
        and inputs.previous_vwap is not None
        and inputs.previous_close >= inputs.previous_vwap
        and inputs.close < inputs.vwap
    )
    cross_under_ema = (
        inputs.previous_close is not None
        and inputs.previous_ema is not None
        and inputs.previous_close >= inputs.previous_ema
        and inputs.close < inputs.ema
    )
    cross_over_vwap = (
        inputs.previous_close is not None
        and inputs.previous_vwap is not None
        and inputs.previous_close <= inputs.previous_vwap
        and inputs.close > inputs.vwap
    )
    cross_over_ema = (
        inputs.previous_close is not None
        and inputs.previous_ema is not None
        and inputs.previous_close <= inputs.previous_ema
        and inputs.close > inputs.ema
    )

    if enter_long and inputs.position_side < 0:
        return "reverse_long"
    if enter_short and inputs.position_side > 0:
        return "reverse_short"
    if inputs.position_side > 0:
        price_exit = inputs.entry_price is not None and (
            inputs.close - inputs.entry_price >= inputs.target_points
            or inputs.close - inputs.entry_price <= -inputs.stop_loss_points
        )
        if cross_under_vwap or cross_under_ema or price_exit or inputs.exit_time:
            return "exit_long"
        return None
    if inputs.position_side < 0:
        price_exit = inputs.entry_price is not None and (
            inputs.entry_price - inputs.close >= inputs.target_points
            or inputs.entry_price - inputs.close <= -inputs.stop_loss_points
        )
        if cross_over_vwap or cross_over_ema or price_exit or inputs.exit_time:
            return "exit_short"
        return None
    if enter_long:
        return "enter_long"
    if enter_short:
        return "enter_short"
    return None


class VwapTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 449813 configuration.

    The legacy fixed ``trade_size`` (1 BTC) is replaced by managed capital-fraction
    sizing: ``initial_capital * leverage * order_fraction`` is the target opening
    notional, capped by Runtime current equity.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 21
    stop_loss_points: PositiveFloat = 100.0
    target_points: PositiveFloat = 200.0
    entry_session: str = "0950-1430"
    exit_session: str = "1515-1525"
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class VwapTradingStrategy(Strategy):
    """EMA, UTC daily VWAP, and rising-volume strategy migrated from FMZ 449813.

    Signals are evaluated at the close of one-hour bars. Session checks use the
    bar opening time, matching Pine ``time`` behavior. Stop-loss and target
    thresholds are fixed price points and are also evaluated from the bar close.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens the new side only in ``on_position_closed``
    once flat with no pending orders. Every exit (including the source point stop)
    cancels open orders and closes reduce-only, latched until actually flat with no
    pending orders. After a restart the stop/target anchor is rebuilt from the actual
    average fill (``avg_px_open``); a net position without a strategy position record
    is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit latch and restart-safe stop anchor.
    """

    def __init__(self, config: VwapTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be at least 0.01")
        _session_minutes(config.entry_session)
        _session_minutes(config.exit_session)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema: float | None = None
        self._vwap_numerator = 0.0
        self._vwap_volume = 0.0
        self._vwap_date: date | None = None
        self._previous_close: float | None = None
        self._previous_volume: float | None = None
        self._previous_ema: float | None = None
        self._previous_vwap: float | None = None
        self._entry_price: float | None = None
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
            values = self._update_indicators(data)
            self._stash_bar(data, *values)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        ema, vwap, bar_open = self._update_indicators(bar)
        self._trade(bar, ema, vwap, bar_open)
        self._stash_bar(bar, ema, vwap, bar_open)

    def _trade(self, bar: Bar, ema: float, vwap: float, bar_open: datetime) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        position_side = self._position_side()
        if self._exit_pending:
            if self._latch_exit(position_side != 0):
                return
            position_side = 0
        if position_side != 0 and self._entry_price is None:
            # Restart: rebuild the stop/target anchor from the actual average fill.
            self._entry_price = self._average_entry()
            if self._entry_price is None:
                self._latch_exit(True)
                return
        action = _signal_action(
            _SignalInputs(
                open=open_price,
                close=close,
                volume=bar.volume.as_double(),
                previous_volume=self._previous_volume,
                ema=ema,
                vwap=vwap,
                previous_close=self._previous_close,
                previous_ema=self._previous_ema,
                previous_vwap=self._previous_vwap,
                entry_allowed=_in_session(bar_open, self.config.entry_session),
                exit_time=_in_session(bar_open, self.config.exit_session),
                position_side=position_side,
                entry_price=self._entry_price,
                stop_loss_points=float(self.config.stop_loss_points),
                target_points=float(self.config.target_points),
            ),
        )

        if not self._has_pending():
            self._execute_action(action, close)

    def _update_indicators(self, bar: Bar) -> tuple[float, float, datetime]:
        bar_close = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        bar_open = bar_close - timedelta(hours=1)
        close = bar.close.as_double()
        alpha = 2.0 / (int(self.config.ema_length) + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema

        if self._vwap_date != bar_open.date():
            self._vwap_date = bar_open.date()
            self._vwap_numerator = 0.0
            self._vwap_volume = 0.0
        source = (bar.high.as_double() + bar.low.as_double() + close) / 3.0
        volume = bar.volume.as_double()
        self._vwap_numerator += source * volume
        self._vwap_volume += volume
        vwap = source if self._vwap_volume == 0.0 else self._vwap_numerator / self._vwap_volume
        return self._ema, vwap, bar_open

    def _stash_bar(self, bar: Bar, ema: float, vwap: float, bar_open: datetime) -> None:
        self._previous_close = bar.close.as_double()
        self._previous_volume = bar.volume.as_double()
        self._previous_ema = ema
        self._previous_vwap = vwap

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _execute_action(self, action: str | None, close: float) -> None:
        if action in {"exit_long", "exit_short"}:
            self._entry_price = None
            self._latch_exit(True)
            return
        side = OrderSide.BUY if action in {"enter_long", "reverse_long"} else OrderSide.SELL
        if action in {"reverse_long", "reverse_short"}:
            # Close the opposite position first; open only once actually flat.
            self._entry_price = None
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action in {"enter_long", "enter_short"}:
            self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float) -> bool:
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
        self._entry_price = price
        return True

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._ema = None
        self._vwap_numerator = 0.0
        self._vwap_volume = 0.0
        self._vwap_date = None
        self._previous_close = None
        self._previous_volume = None
        self._previous_ema = None
        self._previous_vwap = None
        self._entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
