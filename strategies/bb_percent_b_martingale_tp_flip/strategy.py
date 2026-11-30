from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


def martingale_add_multiplier(entry_count: int, martin_factor: float) -> float:
    """Return the bounded base-leg multiplier for the next Martingale add."""
    if entry_count < 1:
        raise ValueError("entry_count must include the initial filled entry")
    return float(martin_factor) * (1.0 + float(martin_factor)) ** (entry_count - 1)


def martingale_total_multiplier(max_entries: int, martin_factor: float) -> float:
    """Return maximum cumulative exposure in base-leg units."""
    if max_entries < 1:
        raise ValueError("max_entries must be positive")
    return (1.0 + float(martin_factor)) ** (max_entries - 1)


class BbPercentBMartingaleTpFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    use_martingale: bool = True
    martin_factor: PositiveFloat = 2.0
    add_adverse_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    max_entries: PositiveInt = 6
    warmup_days: PositiveInt = 90


class BbPercentBMartingaleTpFlip(Strategy):
    """BB %B 0/1 cross entries with bounded Martingale adds and fixed exits.

    FMZ index 4496 (布林带策略止盈和马丁格尔倍投.md). Pine: ``bb = (src-lower)/(upper-lower)``;
    long on ``crossover(bb, 0)``; short on ``crossunder(bb, 1)``; pyramiding 6.
    Source indentation is broken; executable intent from comments plus the
    ``close vs avg`` compares: add ``qty = position_size * martinFactor`` when
    long and close is 5% below average, or short and close is 5% above average
    (Pine wrote ``close < avg*1.05`` for shorts — that fires on almost every
    short; port uses the symmetric adverse 5%). ``strategy.exit(..., profit=
    avg*1.1)`` is ticks-not-price; ported as 10% of average. Pine short TP is
    gated on ``position_size > 0`` (dead); short TP is enabled symmetrically.
    Source has no period; used ``1-HOUR-LAST-EXTERNAL``. The source's first-leg
    ``initialQty=0.001`` and ``position_size * martinFactor`` adds are mapped to
    managed capital-fraction sizing. With factor 2, each add remains 2× the
    filled position implied by the unrounded sequence, while current equity,
    filled exposure, and reserved opening exposure bound every order. A 10%
    average-price stop-loss supplies the minimum loss protection absent from
    the source; exits use the actual position reduce-only.
    Changelog 2026-08-19: replace ``notional_fraction`` with ``min_quantity``;
    hardcoded 0.001 fails on SOL/HYPE (increment 0.01).
    """

    def __init__(self, config: BbPercentBMartingaleTpFlipConfig) -> None:
        super().__init__(config)
        maximum_multiplier = (
            martingale_total_multiplier(int(config.max_entries), float(config.martin_factor))
            if config.use_martingale
            else 1.0
        )
        if float(config.order_fraction) * maximum_multiplier > float(
            config.max_total_exposure_fraction,
        ):
            raise ValueError(
                "maximum Martingale exposure must be <= max_total_exposure_fraction",
            )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_bb: float | None = None
        self._entry_count = 0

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
        long_sig, short_sig, close, high, low = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._take_profit_hit(high, low, long=is_long) or self._stop_loss_hit(
                high,
                low,
                long=is_long,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_count = 0
                is_long = is_short = False

        if self._has_pending():
            return

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_count = 0
            if self._enter(OrderSide.BUY, close):
                self._entry_count = 1
                is_long, is_short = True, False
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_count = 0
            if self._enter(OrderSide.SELL, close):
                self._entry_count = 1
                is_long, is_short = False, True

        if self.config.use_martingale and (is_long or is_short):
            self._maybe_add(close, long=is_long)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_bb = self._prev_bb
        self._closes.append(close)
        bands = self._bands()
        long_sig = short_sig = False
        if bands is not None:
            _, upper, lower = bands
            width = upper - lower
            bb = (close - lower) / width if width != 0.0 else 0.5
            if prior_bb is not None:
                long_sig = crossed_over(prior_bb, 0.0, bb, 0.0)
                short_sig = crossed_under(prior_bb, 1.0, bb, 1.0)
            self._prev_bb = bb
        if not trade:
            return False, False, close, high, low
        return long_sig, short_sig, close, high, low

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _take_profit_hit(self, high: float, low: float, *, long: bool) -> bool:
        avg = self._avg_px()
        if avg is None or avg <= 0.0:
            return False
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if long:
            return high >= avg * (1.0 + tp_pct)
        return low <= avg * (1.0 - tp_pct)

    def _stop_loss_hit(self, high: float, low: float, *, long: bool) -> bool:
        avg = self._avg_px()
        if avg is None or avg <= 0.0:
            return False
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        if long:
            return low <= avg * (1.0 - stop_pct)
        return high >= avg * (1.0 + stop_pct)

    def _maybe_add(self, close: float, *, long: bool) -> None:
        if self._entry_count >= int(self.config.max_entries):
            return
        avg = self._avg_px()
        if avg is None or avg <= 0.0:
            return
        adverse = float(self.config.add_adverse_pct) / 100.0
        should_add = close < avg * (1.0 - adverse) if long else close > avg * (1.0 + adverse)
        if not should_add:
            return
        multiplier = martingale_add_multiplier(
            self._entry_count,
            float(self.config.martin_factor),
        )
        qty = self._managed_qty(close, strategy_size_multiplier=multiplier)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if long else OrderSide.SELL,
                quantity=qty,
            ),
        )
        self._entry_count += 1

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._managed_qty(price, strategy_size_multiplier=1.0)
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

    def _managed_qty(self, price: float, *, strategy_size_multiplier: float):
        """Size every exposure increase from current equity and total exposure."""
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = (
                sizing_snapshot(self, price)
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=strategy_size_multiplier,
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-percent-b-martingale-tp-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-percent-b-martingale-tp-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "strategy_size_multiplier": strategy_size_multiplier,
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

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_bb = None
        self._entry_count = 0
