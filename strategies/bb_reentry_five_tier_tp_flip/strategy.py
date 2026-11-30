from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def in_session_minutes(ts_ns: int, start_minute: int, end_minute: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    minute = dt.hour * 60 + dt.minute
    return start_minute <= minute < end_minute


class BbReentryFiveTierTpFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 0.01
    tp1_pct: PositiveFloat = 0.005
    tp2_pct: PositiveFloat = 0.01
    tp3_pct: PositiveFloat = 0.015
    tp4_pct: PositiveFloat = 0.02
    tp5_pct: PositiveFloat = 0.025
    allow_add_to_position: bool = True
    session_start_minute: PositiveInt = 570
    session_end_minute: PositiveInt = 960
    warmup_days: PositiveInt = 30


class BbReentryFiveTierTpFlip(Strategy):
    """BB band reentry with five partial take-profits and percent stop.

    FMZ index 4140 (Multi-Level-Bollinger-Bands-Mean-Reversion-Trading-Strategy.md).
    Long on lower-band reclaim; short on upper-band reject; five 20% limit exits plus
    opposite-band final tier; 1% stop. Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.
    Session filter ``0930-1600`` mapped to UTC minutes (crypto deviation documented).
    2026-08-18: TP/SL anchor to position avg_px_open (Pine position_avg_price), not last entry;
    do not skip exit management when entry orders are pending. Managed ``order_fraction``
    replaces the source's account-balance sizing; the shared V3 exposure cap bounds re-entry
    accumulation while all exits remain reduce-only.
    """

    def __init__(self, config: BbReentryFiveTierTpFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._tp_hits = [False] * 5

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

        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        state = self._advance(bar, trade=True)
        if state is None or prior_close is None or prior_upper is None or prior_lower is None:
            return

        _, upper, lower = state
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._manage_exits(is_long=is_long, high=high, low=low, upper=upper, lower=lower):
                return

        if self._has_pending():
            return

        if not in_session_minutes(
            bar.ts_event,
            int(self.config.session_start_minute),
            int(self.config.session_end_minute),
        ):
            return

        long_cond = crossed_over(prior_close, prior_lower, close, lower) or (
            low < lower and close > lower
        )
        short_cond = crossed_under(prior_close, prior_upper, close, upper) or (
            high > upper and close < upper
        )

        if long_cond and (self.config.allow_add_to_position or not is_long):
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_exits()
            if not is_long or self.config.allow_add_to_position:
                self._open(OrderSide.BUY, close)
        elif short_cond and (self.config.allow_add_to_position or not is_short):
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_exits()
            if not is_short or self.config.allow_add_to_position:
                self._open(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = float(self.config.bb_mult) * pstdev(window)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        basis, upper, lower = bands
        if trade:
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
        else:
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
        return basis, upper, lower

    def _open(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._reset_exits()
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _reset_exits(self) -> None:
        self._tp_hits = [False] * 5

    def _manage_exits(
        self,
        *,
        is_long: bool,
        high: float,
        low: float,
        upper: float,
        lower: float,
    ) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False

        direction = 1.0 if is_long else -1.0
        stop = entry * (1.0 - direction * float(self.config.stop_loss_pct))
        if (is_long and low <= stop) or (not is_long and high >= stop):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_exits()
            return True

        tp_pcts = (
            float(self.config.tp1_pct),
            float(self.config.tp2_pct),
            float(self.config.tp3_pct),
            float(self.config.tp4_pct),
            float(self.config.tp5_pct),
        )
        tp_prices = [entry * (1.0 + direction * pct) for pct in tp_pcts]
        tp_prices[4] = upper if is_long else lower

        for idx, target in enumerate(tp_prices):
            if self._tp_hits[idx]:
                continue
            hit = high >= target if is_long else low <= target
            if not hit:
                continue
            self._tp_hits[idx] = True
            self._reduce_fraction(0.2)
            if not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
                self.config.instrument_id
            ):
                self._reset_exits()
                return True
        return False

    def _reduce_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        if raw <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if float(qty) <= 0.0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size each re-entry through current-equity and exposure-aware V3 sizing."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-reentry-five-tier-tp-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-reentry-five-tier-tp-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
