from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


STRATEGY_SLUG = "money-flow-ema-diff-stance-flip"


class MoneyFlowEmaDiffStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 9
    slow_period: PositiveInt = 30
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MoneyFlowEmaDiffStanceFlip(Strategy):
    """Sticky money-flow EMA difference long/short stance flip.

    FMZ index 5201 (Chaikin-Oscillator-Strategy.md). Executable Pine sums
    ``(close-open)/(high-low)*volume`` then EMAs over fast/slow windows and
    trades sticky pos from the difference. Source ``period: 3h`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); fast/slow rescaled 3→9, 10→30.

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A stance flip
    closes reduce-only first and opens the new side only in ``on_position_closed``
    once flat with nothing pending. V3 adds a ``stop_loss_pct`` loss exit from the
    actual average entry price (``avg_px_open``, so it survives a restart), checked
    on completed bars; the stop, and a net position without a strategy position
    record, close through a persistent exit latch (cancel orders, keep closing
    reduce-only until flat; no entry meanwhile). The sticky stance can re-enter
    the same side on a later bar after a stop, as the source stance dictates.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flips, added percent stop and exit latch.
    """

    def __init__(self, config: MoneyFlowEmaDiffStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._len_max = max(int(config.fast_period), int(config.slow_period))
        self._len_min = min(int(config.fast_period), int(config.slow_period))
        self._sum_max: deque[float] = deque(maxlen=self._len_max)
        self._sum_min: deque[float] = deque(maxlen=self._len_min)
        self._ema_max: float | None = None
        self._ema_min: float | None = None
        self._pos = 0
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
        desired = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if self._has_pending():
            return
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if self._stop_hit(bar.high.as_double(), bar.low.as_double(), entry, is_long=is_long):
                self._latch_exit(True)
                return
        if desired is None:
            return
        close = bar.close.as_double()
        if desired == 1 and not is_long:
            self._open(OrderSide.BUY, close, close_first=is_short, closing=False)
        elif desired == -1 and not is_short:
            self._open(OrderSide.SELL, close, close_first=is_long, closing=False)

    def _money_flow(self, open_: float, high: float, low: float, close: float, volume: float) -> float:
        span = high - low
        if span <= 0.0 or span * volume <= 0.0:
            return 0.0
        return (close - open_) / span * volume

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        flow = self._money_flow(open_, high, low, close, volume)
        self._sum_max.append(flow)
        self._sum_min.append(flow)
        if len(self._sum_max) < self._len_max or len(self._sum_min) < self._len_min:
            return None
        sum_max = sum(self._sum_max)
        sum_min = sum(self._sum_min)
        self._ema_max = _ema_next(self._ema_max, sum_max, self._len_max)
        self._ema_min = _ema_next(self._ema_min, sum_min, self._len_min)
        n_res = self._ema_max - self._ema_min
        if n_res > 0.0:
            pos = 1
        elif n_res < 0.0:
            pos = -1
        else:
            pos = self._pos
        self._pos = pos
        if self.config.trade_reverse:
            pos = -pos if pos != 0 else 0
        if not trade:
            return None
        return pos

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

    def _open(self, side: OrderSide, price: float, *, close_first: bool, closing: bool) -> None:
        if close_first or closing:
            # Close the old side first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            if close_first:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, entry: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._sum_max.clear()
        self._sum_min.clear()
        self._ema_max = None
        self._ema_min = None
        self._pos = 0
        self._exit_pending = False
        self._deferred_entry = None
