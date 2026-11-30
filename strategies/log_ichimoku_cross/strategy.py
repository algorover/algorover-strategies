from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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

STRATEGY_SLUG = "log-ichimoku-cross"


class _LogDonchian:
    def __init__(self, period: int) -> None:
        self._log_lows: deque[float] = deque(maxlen=period)
        self._log_highs: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, log_low: float | None, log_high: float | None) -> None:
        if log_low is None or log_high is None:
            return
        self._log_lows.append(log_low)
        self._log_highs.append(log_high)
        if len(self._log_lows) == self._log_lows.maxlen:
            self.value = (min(self._log_lows) + max(self._log_highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._log_lows.clear()
        self._log_highs.clear()
        self.value = None


class LogIchimokuCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span2_period: PositiveInt = 52
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LogIchimokuCross(Strategy):
    """Log-space Ichimoku lead-line crossover flips.

    FMZ index 3312. Conversion/base donchian midlines and their average (lead1)
    versus a 52-period log donchian (lead2) drive ``crossover``/``crossunder``
    entries. Cloud plots and displacement offset are display-only. Pine binds a
    single symbol (BTC_USDT header); cross-variety refers to log-scale methodology,
    not dual ``instrument_id`` wiring. 1-hour bars per backtest header.

    Changelog:
    - 2026-08-14: Initial port; single-instrument log Ichimoku cross flips.
    - 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
      stop_loss_pct loss exit (not in the source) and exit latch.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite cross closes the open
    position reduce-only first and defers the new side until ``on_position_closed``
    proves the account flat with no pending orders. ``stop_loss_pct`` closes
    reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending; no entry on that path.
    """

    def __init__(self, config: LogIchimokuCrossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._conversion = _LogDonchian(int(config.conversion_period))
        self._base = _LogDonchian(int(config.base_period))
        self._lead2 = _LogDonchian(int(config.lagging_span2_period))
        self._prev_lead1: float | None = None
        self._prev_lead2: float | None = None
        self._prev_log_low: float | None = None
        self._prev_log_high: float | None = None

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
        cross = self._advance(bar)
        if cross is None:
            return
        up, down = cross
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if up and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif down and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        log_low = math.log(low) if self._prev_log_low is not None and low > 0.0 else None
        log_high = math.log(high) if self._prev_log_high is not None and high > 0.0 else None
        self._prev_log_low = low
        self._prev_log_high = high
        self._conversion.update(log_low, log_high)
        self._base.update(log_low, log_high)
        self._lead2.update(log_low, log_high)
        if not (self._conversion.initialized and self._base.initialized and self._lead2.initialized):
            return None
        assert self._conversion.value is not None and self._base.value is not None
        lead1 = (self._conversion.value + self._base.value) / 2.0
        lead2 = self._lead2.value
        assert lead2 is not None
        if self._prev_lead1 is None or self._prev_lead2 is None:
            self._prev_lead1 = lead1
            self._prev_lead2 = lead2
            return None
        up = self._prev_lead1 <= self._prev_lead2 and lead1 > lead2
        down = self._prev_lead1 >= self._prev_lead2 and lead1 < lead2
        self._prev_lead1 = lead1
        self._prev_lead2 = lead2
        return up, down

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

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
        self._conversion.reset()
        self._base.reset()
        self._lead2.reset()
        self._prev_lead1 = self._prev_lead2 = None
        self._prev_log_low = self._prev_log_high = None
        self._exit_pending = False
        self._deferred_entry = None
