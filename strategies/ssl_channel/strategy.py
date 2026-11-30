from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ssl_levels(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    prev_hlv: int,
) -> tuple[int, float, float]:
    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = prev_hlv
    if hlv < 0:
        return hlv, sma_low, sma_high
    return hlv, sma_high, sma_low


def risk_exit(
    *,
    close: float,
    entry: float,
    is_long: bool,
    stop_distance: float,
    take_profit_distance: float,
) -> bool:
    if entry <= 0.0 or stop_distance <= 0.0 or take_profit_distance <= 0.0:
        return False
    if is_long:
        return close <= entry - stop_distance or close >= entry + take_profit_distance
    return close >= entry + stop_distance or close <= entry - take_profit_distance


STRATEGY_SLUG = "ssl-channel"


class SslChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """No-Nonsense SSL channel confirmation with ATR stop/target."""

    instrument_id: InstrumentId
    bar_type: BarType
    ssl_period: PositiveInt = 10
    atr_period: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_take_profit_mult: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SslChannel(Strategy):
    """SSL Channel crossover trend strategy (FMZ No-Nonsense SSL).

    Long when SSL up crosses above SSL down; short on the opposite cross.
    Opposite cross flips/exits; ATR multiples provide stop and take-profit.

    2026-08-11: the source closes and reopens the opposite side in the same
    bar on a reverse cross (``strategy.close`` + ``strategy.order`` both
    gated on the same condition). This port previously only closed on a
    reverse cross and waited for a brand new cross to re-enter, which was a
    real behavioural gap (the closing bar's already-computed cross signal was
    discarded); fixed by re-entering the opposite side immediately after the
    reverse-cross close (unless an ATR stop/target hit at the same time, which
    takes priority and does not re-enter).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A reverse cross closes reduce-only first and opens the new side
    only in ``on_position_closed`` once flat with nothing pending (the port closed and
    opened in the same bar). The ATR stop/target from the actual average entry is kept
    (after a restart the current ATR distances are used); a net position without a strategy
    position record is closed. Stop/target exits latch (cancel orders, reduce-only close)
    until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: SslChannelConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.01:
            raise ValueError("atr_stop_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.sma_high = SimpleMovingAverage(config.ssl_period)
        self.sma_low = SimpleMovingAverage(config.ssl_period)
        self.atr = AverageTrueRange(config.atr_period)
        self._hlv = 0
        self._entry = 0.0
        self._stop_distance = 0.0
        self._tp_distance = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        ready = self.sma_high.initialized and self.sma_low.initialized and self.atr.initialized
        if ready:
            if self._hlv < 0:
                prev_up, prev_down = self.sma_low.value, self.sma_high.value
            else:
                prev_up, prev_down = self.sma_high.value, self.sma_low.value
        else:
            prev_up = prev_down = 0.0
        self._update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        entry = self._average_entry() if in_position else None
        if self._exit_pending or (in_position and entry is None):
            # A net position without a strategy position record is closed, never held unprotected.
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not ready or not self.atr.initialized:
            return
        if self._has_pending():
            return
        if self._hlv < 0:
            up, down = self.sma_low.value, self.sma_high.value
        else:
            up, down = self.sma_high.value, self.sma_low.value
        cross_long = prev_up <= prev_down and up > down
        cross_short = prev_up >= prev_down and up < down
        close = bar.close.as_double()
        atr = self.atr.value
        stop = atr * float(self.config.atr_stop_mult)
        tp = atr * float(self.config.atr_take_profit_mult)
        if in_position:
            flip = (is_long and cross_short) or (is_short and cross_long)
            hit = risk_exit(
                close=close,
                entry=entry,
                is_long=is_long,
                stop_distance=self._stop_distance or stop,
                take_profit_distance=self._tp_distance or tp,
            )
            if hit:
                self._entry = self._stop_distance = self._tp_distance = 0.0
                self._latch_exit(True)
            elif flip:
                self._entry = self._stop_distance = self._tp_distance = 0.0
                if is_long and self.config.allow_short:
                    self._flip(OrderSide.SELL, close, stop, tp)
                elif is_short and self.config.allow_long:
                    self._flip(OrderSide.BUY, close, stop, tp)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self.config.allow_long and cross_long:
            self._enter(OrderSide.BUY, close, stop, tp)
        elif self.config.allow_short and cross_short:
            self._enter(OrderSide.SELL, close, stop, tp)

    def _update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.sma_high.update_raw(high)
        self.sma_low.update_raw(low)
        self.atr.update_raw(high, low, close)
        if self.sma_high.initialized and self.sma_low.initialized:
            self._hlv, _, _ = ssl_levels(
                close=close,
                sma_high=self.sma_high.value,
                sma_low=self.sma_low.value,
                prev_hlv=self._hlv or 0,
            )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, stop: float, tp: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        self._entry, self._stop_distance, self._tp_distance = price, stop, tp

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

    def _flip(self, side: OrderSide, price: float, stop: float, tp: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, stop, tp)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        deferred = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*deferred)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.sma_high.reset()
        self.sma_low.reset()
        self.atr.reset()
        self._hlv = 0
        self._entry = self._stop_distance = self._tp_distance = 0.0
        self._exit_pending = False
        self._deferred_entry = None
