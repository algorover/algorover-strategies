from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "time-bar-rotation-alternate-flip"


class TimeBarRotationAlternateFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    active_window_bars: PositiveInt = 500
    hold_bars: PositiveInt = 3
    swing_hold_bars: PositiveInt = 2
    swing_enabled: bool = False
    allow_long: bool = True
    allow_short: bool = True
    expected_backtest_days: PositiveInt = 90
    bar_interval_hours: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TimeBarRotationAlternateFlip(Strategy):
    """Time-window bar-count rotation alternating long and short.

    FMZ index 4727 (智能时间周期多空轮动均衡交易策略). Executable Pine: trade only
    within the last ``active_window_bars``; non-swing mode alternates long/short after
    ``barsPaused >= 1``, holds ``hold_bars`` then ``strategy.close_all``; swing mode
    flips every ``swing_hold_bars``. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    Review 2026-08-19: ``inActivePeriod``
    uses ``expected_backtest_days`` + ``warmup_days`` to approximate Pine
    ``last_bar_index`` (was always true when ``_last_bar_index`` tracked the current bar).
    """

    def __init__(self, config: TimeBarRotationAlternateFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_index = -1
        self._position_held = 0
        self._bars_held = 0
        self._bars_paused = 0
        self._last_action = "none"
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
            self._bar_index += 1

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._bar_index += 1
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not self._in_active_period():
            return

        close = bar.close.as_double()
        self._position_held = 1 if is_long else -1 if is_short else 0

        if self.config.swing_enabled:
            self._run_swing_mode(close)
        else:
            self._run_hold_mode(close)

    def _expected_last_bar_index(self) -> int:
        bars_per_day = 24 // int(self.config.bar_interval_hours)
        total_bars = (
            int(self.config.warmup_days) + int(self.config.expected_backtest_days)
        ) * bars_per_day
        return total_bars - 1

    def _in_active_period(self) -> bool:
        window = int(self.config.active_window_bars)
        return self._bar_index >= self._expected_last_bar_index() - (window - 1)

    def _run_swing_mode(self, close: float) -> None:
        if self._position_held == 0:
            if self._last_action != "long":
                self._open_long(close)
                self._last_action = "long"
            else:
                self._open_short(close)
                self._last_action = "short"
            return

        self._bars_held += 1
        if self._bars_held < int(self.config.swing_hold_bars):
            return
        if self._position_held == 1:
            self._open_short(close)
            self._last_action = "short"
        else:
            self._open_long(close)
            self._last_action = "long"

    def _run_hold_mode(self, close: float) -> None:
        if self._position_held == 0 and self._bars_paused >= 1:
            if self.config.allow_long and self.config.allow_short:
                if self._last_action != "long":
                    self._open_long(close)
                    self._last_action = "long"
                else:
                    self._open_short(close)
                    self._last_action = "short"
            elif self.config.allow_long:
                self._open_long(close)
                self._last_action = "long"
            elif self.config.allow_short:
                self._open_short(close)
                self._last_action = "short"
            self._bars_paused = 0
            return

        if self._position_held != 0:
            self._bars_held += 1
            if self._bars_held >= int(self.config.hold_bars):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._position_held = 0
                self._bars_held = 0
                self._bars_paused = 0
        else:
            self._bars_paused += 1

    def _open_long(self, close: float) -> None:
        if self._has_pending():
            return
        self._flip_to(OrderSide.BUY, close)
        self._position_held = 1
        self._bars_held = 0

    def _open_short(self, close: float) -> None:
        if self._has_pending():
            return
        self._flip_to(OrderSide.SELL, close)
        self._position_held = -1
        self._bars_held = 0

    def _flip_to(self, side: OrderSide, close: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry
        is deferred to ``on_position_closed`` once actually flat."""
        trade_id = self.config.instrument_id
        buying = side == OrderSide.BUY
        opposite = self.portfolio.is_net_short(trade_id) if buying else self.portfolio.is_net_long(trade_id)
        same = self.portfolio.is_net_long(trade_id) if buying else self.portfolio.is_net_short(trade_id)
        if opposite:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if not same:
            self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self._bar_index = -1
        self._position_held = 0
        self._bars_held = 0
        self._bars_paused = 0
        self._last_action = "none"
        self._exit_pending = False
        self._deferred_entry = None
