from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.enums import OrderSide, PositionSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma-ohlc4-offset-pyramid-flip"
# Float tolerance for the static leg-budget invariant (e.g. 3 x 0.1 vs 0.3).
_ENVELOPE_TOLERANCE = 1e-9


class MaOhlc4OffsetPyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 3
    short_level_1_pct: PositiveFloat = 5.0
    short_level_2_pct: PositiveFloat = 10.0
    short_level_3_pct: PositiveFloat = 15.0
    long_level_1_pct: PositiveFloat = 5.0
    long_level_2_pct: PositiveFloat = 10.0
    long_level_3_pct: PositiveFloat = 15.0
    enable_short_1: bool = True
    enable_short_2: bool = True
    enable_short_3: bool = True
    enable_long_1: bool = True
    enable_long_2: bool = True
    enable_long_3: bool = True
    max_pyramid_legs: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # Per-leg fraction: legacy notional_fraction 0.30 / max_pyramid_legs 3.
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaOhlc4OffsetPyramidFlip(Strategy):
    """OHLC4 SMA offset pyramid with mid-MA take-profit.

    FMZ index 3866 (Multi-MA-Limit-Order-Trading-Strategy.md). Pine places limit
    entries at MA*(1±level%) and take-profit at the mid MA; bar-only port fills
    when bar range touches each level (limit approximation). Three-leg pyramid per
    side; mid-MA exit on touch. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: logic review — add L2/L3/S2/S3 while already positioned
    (Pine ``lots`` gate), not only on flat entry.

    V3 topology: same-event and cross-event pyramid of at most three legs in one
    netting position; a side is only opened from flat (no reversal). Every leg is one
    exposure-increasing market order sized by the shared managed capital-fraction
    decision (``initial_capital x leverage x order_fraction`` per leg, legacy
    0.30 / 3 = 0.1) against a fresh Runtime snapshot of current equity, filled legs and
    reserved opening orders. Legs submitted earlier on the same bar are excluded from
    the snapshot and added back at their submitted notional, so each is reserved
    exactly once. Legs are bounded by the source's three levels with the static
    invariant ``order_fraction x max_pyramid_legs <= max_total_exposure_fraction <= 1``.
    Migration-added loss exit: ``stop_loss_pct`` from the actual average fill, checked
    on completed bars; it cancels open orders and latches reduce-only closes until
    actually flat with no pending orders. The stop needs no stored state, so a
    position found after a restart is protected from its ``avg_px_open``; a net
    position without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 per-leg managed sizing, bounded legs,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MaOhlc4OffsetPyramidFlipConfig) -> None:
        super().__init__(config)
        max_legs = int(config.max_pyramid_legs)
        if max_legs != 3:
            raise ValueError("max_pyramid_legs must be 3 for Pine parity")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if (
            config.order_fraction * max_legs
            > config.max_total_exposure_fraction + _ENVELOPE_TOLERANCE
        ):
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ohlc4: deque[float] = deque(maxlen=int(config.ma_length))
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
            self._append_ohlc4(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                self._append_ohlc4(bar)
                return
            is_long = is_short = False

        ma = self._ma_value(bar)
        if ma is None:
            self._append_ohlc4(bar)
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if is_long and high >= ma:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._append_ohlc4(bar)
            return
        if is_short and low <= ma:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._append_ohlc4(bar)
            return

        if self._has_pending():
            self._append_ohlc4(bar)
            return

        long_lines = self._long_lines(ma)
        short_lines = self._short_lines(ma)
        legs = self._leg_count()
        prior_legs: list[tuple[str, float]] = []

        if legs >= 0:
            long_legs = max(legs, 0)
            if self.config.enable_long_1 and long_legs == 0 and low <= long_lines[0]:
                self._enter(OrderSide.BUY, close, prior_legs)
                long_legs = 1
            if self.config.enable_long_2 and long_legs <= 1 and low <= long_lines[1]:
                self._enter(OrderSide.BUY, close, prior_legs)
                long_legs = max(long_legs, 2)
            if self.config.enable_long_3 and long_legs <= 2 and low <= long_lines[2]:
                self._enter(OrderSide.BUY, close, prior_legs)
            if long_legs > 0:
                self._append_ohlc4(bar)
                return

        if legs <= 0:
            short_legs = -legs if legs < 0 else 0
            if self.config.enable_short_1 and short_legs == 0 and high >= short_lines[0]:
                self._enter(OrderSide.SELL, close, prior_legs)
                short_legs = 1
            if self.config.enable_short_2 and short_legs <= 1 and high >= short_lines[1]:
                self._enter(OrderSide.SELL, close, prior_legs)
                short_legs = max(short_legs, 2)
            if self.config.enable_short_3 and short_legs <= 2 and high >= short_lines[2]:
                self._enter(OrderSide.SELL, close, prior_legs)

        self._append_ohlc4(bar)

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _ma_value(self, bar: Bar) -> float | None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        values = list(self._ohlc4) + [ohlc4]
        if len(values) < int(self.config.ma_length):
            return None
        return sum(values[-int(self.config.ma_length) :]) / float(self.config.ma_length)

    def _append_ohlc4(self, bar: Bar) -> None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._ohlc4.append(ohlc4)

    def _long_lines(self, ma: float) -> tuple[float, float, float]:
        return (
            ma * (1.0 - float(self.config.long_level_1_pct) / 100.0),
            ma * (1.0 - float(self.config.long_level_2_pct) / 100.0),
            ma * (1.0 - float(self.config.long_level_3_pct) / 100.0),
        )

    def _short_lines(self, ma: float) -> tuple[float, float, float]:
        return (
            ma * (1.0 + float(self.config.short_level_1_pct) / 100.0),
            ma * (1.0 + float(self.config.short_level_2_pct) / 100.0),
            ma * (1.0 + float(self.config.short_level_3_pct) / 100.0),
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _leg_count(self) -> int:
        positions = self._open_positions()
        if not positions:
            return 0
        side = positions[0].side
        qty = sum(abs(p.quantity.as_double()) for p in positions)
        leg_qty = self._single_leg_qty(float(positions[0].avg_px_open))
        if leg_qty is None or leg_qty <= 0.0:
            return 1 if side == PositionSide.LONG else -1
        legs = int(round(qty / leg_qty))
        return legs if side == PositionSide.LONG else -legs

    def _single_leg_qty(self, price: float):
        """Budget quantity of one leg at ``price`` (fixed budget, no balance read)."""
        assert self.instrument is not None
        if price <= 0.0:
            return None
        c = self.config
        raw = (
            float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)
            / (price * float(self.instrument.multiplier))
        )
        try:
            return self.instrument.make_qty(raw, round_down=True).as_double()
        except ValueError:
            return None

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter(self, side: OrderSide, price: float, prior_legs: list[tuple[str, float]]) -> None:
        """Submit one leg; later legs of the same bar count this one exactly once."""
        assert self.instrument is not None
        quantity = self._qty(price, tuple(prior_legs))
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        prior_legs.append(
            (str(order.client_order_id), float(quantity) * price * float(self.instrument.multiplier))
        )

    def _qty(self, price: float, prior_legs: tuple[tuple[str, float], ...] = ()):
        """Size one leg from the Runtime snapshot plus this event's earlier legs.

        Earlier same-event legs are excluded from the snapshot and added back at their
        submitted notional, so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        assert self.instrument is not None
        try:
            excluded = (
                {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            )
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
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
                reserved_open_order_exposure=reserved,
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ohlc4.clear()
        self._exit_pending = False
