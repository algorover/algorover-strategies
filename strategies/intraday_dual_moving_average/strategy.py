from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "intraday-dual-moving-average"


class IntradayDualMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 10
    long_period: PositiveInt = 40
    market_session: str = "0915-1455"
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class IntradayDualMovingAverage(Strategy):
    """Trade SMA crossovers during the source's UTC intraday session.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed one-unit default_quantity). An
    opposite cross closes the open position reduce-only first and opens only in
    on_position_closed once the account is flat with no pending orders. The source
    out-of-session flattening is kept; the added stop_loss_pct loss exit (not in the
    source) closes reduce-only when a completed bar breaches that percentage from the
    actual average entry price (avg_px_open, so it survives a restart), then latches
    (cancel open orders, keep closing) until flat with nothing pending. A net position
    without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: IntradayDualMovingAverageConfig) -> None:
        super().__init__(config)
        if config.short_period >= config.long_period:
            raise ValueError("short_period must be less than long_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self._session_start, self._session_end = self._parse_session(
            config.market_session,
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_sma = SimpleMovingAverage(int(config.short_period))
        self._long_sma = SimpleMovingAverage(int(config.long_period))
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._pending_entry: tuple[OrderSide, float] | None = None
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
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar, emit_signal=True)
        bar_time = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            tz=timezone.utc,
        )
        minute_of_day = bar_time.hour * 60 + bar_time.minute
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if not self._in_session(
            minute_of_day,
            self._session_start,
            self._session_end,
        ):
            self._pending_entry = None
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not long_signal and not short_signal:
            return

        side = OrderSide.BUY if long_signal else OrderSide.SELL
        same_direction = (long_signal and is_long) or (short_signal and is_short)
        if same_direction:
            return
        if (long_signal and is_short) or (short_signal and is_long):
            self._pending_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        """Enter the opposite side after the reversal close has filled."""
        if event.instrument_id != self.config.instrument_id:
            return
        pending = self._pending_entry
        self._pending_entry = None
        if pending is None or self._exit_pending or not self._is_flat():
            return
        if not self._has_pending_orders():
            self._enter(*pending)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, emit_signal: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_short = self._previous_short
        previous_long = self._previous_long
        self._short_sma.update_raw(close)
        self._long_sma.update_raw(close)
        current_short = float(self._short_sma.value)
        current_long = float(self._long_sma.value)

        signal = (False, False)
        if (
            emit_signal
            and self._short_sma.initialized
            and self._long_sma.initialized
            and previous_short is not None
            and previous_long is not None
        ):
            signal = self._cross_signal(
                previous_short,
                previous_long,
                current_short,
                current_long,
            )
        if self._short_sma.initialized and self._long_sma.initialized:
            self._previous_short = current_short
            self._previous_long = current_long
        return signal

    @staticmethod
    def _cross_signal(
        previous_short: float,
        previous_long: float,
        current_short: float,
        current_long: float,
    ) -> tuple[bool, bool]:
        """Return long and short signals using Pine crossover semantics."""
        long_signal = previous_short <= previous_long and current_short > current_long
        short_signal = previous_short >= previous_long and current_short < current_long
        return long_signal, short_signal

    @staticmethod
    def _parse_session(session: str) -> tuple[int, int]:
        """Convert a Pine HHMM-HHMM session into minute-of-day bounds."""
        try:
            start_text, end_text = session.split("-", maxsplit=1)
            if len(start_text) != 4 or len(end_text) != 4:
                raise ValueError
            start_hour, start_minute = int(start_text[:2]), int(start_text[2:])
            end_hour, end_minute = int(end_text[:2]), int(end_text[2:])
            if not (
                0 <= start_hour < 24
                and 0 <= end_hour < 24
                and 0 <= start_minute < 60
                and 0 <= end_minute < 60
            ):
                raise ValueError
        except (AttributeError, ValueError) as exc:
            raise ValueError("market_session must use valid HHMM-HHMM values") from exc
        return start_hour * 60 + start_minute, end_hour * 60 + end_minute

    @staticmethod
    def _in_session(minute_of_day: int, start: int, end: int) -> bool:
        """Use a half-open interval, including support for overnight sessions."""
        if start <= end:
            return start <= minute_of_day < end
        return minute_of_day >= start or minute_of_day < end

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        if self.instrument is None or self._has_pending_orders():
            return
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_sma.reset()
        self._long_sma.reset()
        self._previous_short = None
        self._previous_long = None
        self._pending_entry = None
        self._exit_pending = False
