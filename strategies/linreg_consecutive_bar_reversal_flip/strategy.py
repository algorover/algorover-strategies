from __future__ import annotations

from collections import deque
from datetime import timedelta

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


def _linreg(values: deque[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    seq = list(values)
    sum_x = sum(range(n))
    sum_y = sum(seq)
    sum_xy = sum(i * seq[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return seq[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1 - offset)


STRATEGY_SLUG = "linreg-consecutive-bar-reversal-flip"


class LinregConsecutiveBarReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_bars_up: PositiveInt = 1
    consecutive_bars_down: PositiveInt = 1
    slope_length: PositiveInt = 14
    max_pyramid_legs: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.75


class LinregConsecutiveBarReversalFlip(Strategy):
    """Consecutive up/down bars with linear-regression slope reversal flip.

    FMZ index 5528 (逆向线性回归策略Reverse-Linear-Regression-Strategy.md).
    Counts consecutive up/down bars; on up bars closes long and may enter or
    pyramid short when ``ups >= consecutiveBarsUp`` and ``lrs <= 0``;
    mirrored for down bars. Pine ``pyramiding=2`` bounds same-direction legs
    (``max_pyramid_legs``). ATR channel is visual-only.
    Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.

    Every opening leg is sized separately through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    per leg; ``order_fraction * max_pyramid_legs`` must fit the envelope). When a
    bar closes the opposite side, the new entry is deferred until
    ``on_position_closed`` proves the account flat with nothing pending; it never
    opens while the old side is live. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a signal bar breaches the percentage from
    the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 per-leg managed sizing, close-then-open
    flip, stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-21: add Pine ``pyramiding=2`` leg tracking.
    """

    def __init__(self, config: LinregConsecutiveBarReversalFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction * max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hlc3: deque[float] = deque(maxlen=int(config.slope_length))
        self._ups = 0
        self._dns = 0
        self._long_legs = 0
        self._short_legs = 0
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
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
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close_long, enter_short, close_short, enter_long = signals
        close = bar.close.as_double()
        max_legs = int(self.config.max_pyramid_legs)
        closing = False

        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._long_legs = 0
            is_long = False
            closing = True

        if enter_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._long_legs = 0
                is_long = False
                closing = True
            if closing:
                # Open only after the close fills and nothing is pending.
                self._deferred_entry = (OrderSide.SELL, close)
            elif is_short:
                if self._short_legs < max_legs and self._enter(OrderSide.SELL, close):
                    self._short_legs += 1
            elif self._enter(OrderSide.SELL, close):
                self._short_legs = 1

        if close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._short_legs = 0
            is_short = False
            closing = True

        if enter_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._short_legs = 0
                is_short = False
                closing = True
            if closing:
                self._deferred_entry = (OrderSide.BUY, close)
            elif is_long:
                if self._long_legs < max_legs and self._enter(OrderSide.BUY, close):
                    self._long_legs += 1
            elif self._enter(OrderSide.BUY, close):
                self._long_legs = 1

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if self._enter(side, price):
            if side == OrderSide.BUY:
                self._long_legs = 1
            else:
                self._short_legs = 1

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._long_legs = 0
        self._short_legs = 0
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

    def _advance(self, bar: Bar, *, trade: bool):
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        self._hlc3.append(hlc3)
        up_bar = open_px < close
        down_bar = open_px > close
        self._ups = self._ups + 1 if up_bar else 0
        self._dns = self._dns + 1 if down_bar else 0
        if len(self._hlc3) < int(self.config.slope_length):
            return None
        lrc = _linreg(self._hlc3, offset=0)
        lrc1 = _linreg(self._hlc3, offset=1)
        lrs = lrc - lrc1
        if not trade:
            return None
        close_long = False
        enter_short = False
        close_short = False
        enter_long = False
        if up_bar:
            close_long = self.portfolio.is_net_long(self.config.instrument_id)
            enter_short = (
                self._ups >= int(self.config.consecutive_bars_up) and lrs <= 0.0
            )
        if down_bar:
            close_short = self.portfolio.is_net_short(self.config.instrument_id)
            enter_long = (
                self._dns >= int(self.config.consecutive_bars_down) and lrs >= 0.0
            )
        return close_long, enter_short, close_short, enter_long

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

    def _qty(self, price: float):
        """Size one leg from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._hlc3.clear()
        self._ups = 0
        self._dns = 0
        self._long_legs = 0
        self._short_legs = 0
        self._exit_pending = False
        self._deferred_entry = None
