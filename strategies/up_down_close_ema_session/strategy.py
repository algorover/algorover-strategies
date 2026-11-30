from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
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


STRATEGY_SLUG = "up-down-close-ema-session"


class UpDownCloseEmaSessionSignal:
    """Compare recent close directions and apply the source EMA and sessions."""

    def __init__(
        self,
        lookback: int = 20,
        ema_period: int = 50,
        session1_start_minute: int = 9 * 60,
        session1_end_minute: int = 12 * 60,
        session2_start_minute: int = 13 * 60,
        session2_end_minute: int = 16 * 60,
    ) -> None:
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        if ema_period <= 0:
            raise ValueError("ema_period must be positive")
        sessions = (
            (session1_start_minute, session1_end_minute),
            (session2_start_minute, session2_end_minute),
        )
        if any(start < 0 or end > 24 * 60 or start >= end for start, end in sessions):
            raise ValueError("sessions must be ordered within one UTC day")
        self.lookback = lookback
        self.ema_period = ema_period
        self.session1_start_minute = session1_start_minute
        self.session1_end_minute = session1_end_minute
        self.session2_start_minute = session2_start_minute
        self.session2_end_minute = session2_end_minute
        self._closes: deque[float] = deque(maxlen=lookback + 1)
        self._ema: float | None = None
        self._current_signal: str | None = None
        self._last_time: datetime | None = None

    @property
    def ema(self) -> float | None:
        """Return the latest EMA value."""
        return self._ema

    def update(self, bar_time: datetime, close: float) -> str | None:
        """Consume one completed bar and return LONG, SHORT, or no new signal."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")
        if close <= 0:
            raise ValueError("close must be positive")

        alpha = 2.0 / (self.ema_period + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
        self._closes.append(close)
        self._last_time = utc_time

        up_count = 0
        down_count = 0
        closes = list(self._closes)
        for index in range(1, len(closes)):
            if closes[index] > closes[index - 1]:
                up_count += 1
            elif closes[index] < closes[index - 1]:
                down_count += 1

        minute = utc_time.hour * 60 + utc_time.minute
        in_session = (
            self.session1_start_minute <= minute < self.session1_end_minute
            or self.session2_start_minute <= minute < self.session2_end_minute
        )
        if in_session and up_count > down_count and close > self._ema:
            if self._current_signal != "LONG":
                self._current_signal = "LONG"
                return "LONG"
        elif in_session and down_count > up_count and close < self._ema:
            if self._current_signal != "SHORT":
                self._current_signal = "SHORT"
                return "SHORT"
        return None

    def reset(self) -> None:
        """Clear close, EMA, session, and signal state."""
        self._closes.clear()
        self._ema = None
        self._current_signal = None
        self._last_time = None


class UpDownCloseEmaSessionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 436755 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 20
    ema_period: PositiveInt = 50
    session1_start_minute: PositiveInt = 540
    session1_end_minute: PositiveInt = 720
    session2_start_minute: PositiveInt = 780
    session2_end_minute: PositiveInt = 960
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0768


class UpDownCloseEmaSessionStrategy(Strategy):
    """Reverse between source long and short signals.

    V3: reversals close reduce-only first and open once flat; an added percent stop
    from the actual average fill latches reduce-only closes.
    """

    def __init__(self, config: UpDownCloseEmaSessionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal = UpDownCloseEmaSessionSignal(
            lookback=int(config.lookback),
            ema_period=int(config.ema_period),
            session1_start_minute=int(config.session1_start_minute),
            session1_end_minute=int(config.session1_end_minute),
            session2_start_minute=int(config.session2_start_minute),
            session2_end_minute=int(config.session2_end_minute),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._route(bar, self._advance(bar))

    def _advance(self, bar: Bar) -> int:
        """Return +1/-1 on a new source signal once trading is allowed, else 0."""
        return self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> int:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        direction = self.signal.update(bar_time, bar.close.as_double())
        if not allow_orders or direction is None:
            return 0
        return 1 if direction == "LONG" else -1

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _route(self, bar: Bar, direction: int) -> None:
        """V3 routing: exit latch, percent stop, then close-first reversals."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit(True)
            return
        if direction == 0 or self._has_pending():
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal.reset()
