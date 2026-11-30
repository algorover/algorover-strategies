from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "hma-price-cross-dollar-bracket-flip"


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        return sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)


class _HmaStream:
    def __init__(self, period: int) -> None:
        half = max(1, period // 2)
        root = max(1, round(sqrt(period)))
        self._half = _WmaStream(half)
        self._full = _WmaStream(period)
        self._root = _WmaStream(root)

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


class HmaPriceCrossDollarBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_length: PositiveInt = 104
    stop_loss_pct: PositiveFloat = 0.0020833333
    take_profit_pct: PositiveFloat = 0.0625
    warmup_days: PositiveInt = 150
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001278492
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0015342


class HmaPriceCrossDollarBracketFlip(Strategy):
    """Price vs HMA cross with absolute-dollar bracket and one position side.

    FMZ index 5218 (Adaptive-Price-Crossing-Moving-Average-Trading-Strategy.md).
    Pine HMA(104): long on ``crossover(close, hma)``, short on crossunder; exit
    bracket uses Pine dollar offsets ($1.25 / $37.5) converted to entry-price
    percent (B-class; defaults match those dollars at ~60k BTC). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Review 2026-08-20: replace literal
    dollar distance with ``stop_loss_pct`` / ``take_profit_pct``.

    Strategy Refactor V3: the former fixed ``2 * min_quantity`` (0.002 BTC) sizing is
    replaced by the shared managed capital-fraction decision with the Runtime exposure
    snapshot (``order_fraction`` is that quantity at the benchmark-window median price).
    The bracket is anchored on the position's actual ``avg_px_open`` (so it also covers a
    restart); a net position without a strategy position record is closed. Bracket exits
    latch (cancel open orders, keep closing reduce-only) until flat with nothing pending;
    a cross against an open position closes it first and opens only in
    ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: HmaPriceCrossDollarBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("stop_loss_pct", "take_profit_pct"):
            if not 0.0001 <= getattr(config, name) < 100:
                raise ValueError(f"{name} must be at least 0.0001 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = _HmaStream(int(config.hma_length))
        self._prev_close: float | None = None
        self._prev_hma: float | None = None
        self._long_open = False
        self._short_open = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        long_sig, short_sig, hma = self._advance(bar, trade=True)
        if hma is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or bracket_hit:
            self._long_open = False
            self._short_open = False
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not is_long and not is_short:
            self._long_open = False
            self._short_open = False

        if long_sig and not self._long_open:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not self._short_open:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        stop = float(self.config.stop_loss_pct)
        take = float(self.config.take_profit_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - stop) or high * 100.0 >= entry * (100.0 + take)
        return high * 100.0 >= entry * (100.0 + stop) or low * 100.0 <= entry * (100.0 - take)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._long_open = False
        self._short_open = False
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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None]:
        close = bar.close.as_double()
        hma = self._hma.update(close)
        long_sig = short_sig = False
        if hma is not None and self._prev_close is not None and self._prev_hma is not None:
            long_sig = self._prev_close <= self._prev_hma and close > hma
            short_sig = self._prev_close >= self._prev_hma and close < hma
        self._prev_close = close
        if hma is not None:
            self._prev_hma = hma
        if not trade:
            return False, False, hma
        return long_sig, short_sig, hma

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._long_open = side == OrderSide.BUY
        self._short_open = side == OrderSide.SELL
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma = _HmaStream(int(self.config.hma_length))
        self._prev_close = None
        self._prev_hma = None
        self._long_open = False
        self._short_open = False
        self._exit_pending = False
        self._deferred_entry = None
