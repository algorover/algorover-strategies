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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema12-quad-pair-pyramid-flip"
# Float tolerance for the static leg-budget invariant (e.g. 4 x 0.075 vs 0.3).
_ENVELOPE_TOLERANCE = 1e-9


class Ema12QuadPairPyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length_1: PositiveInt = 26
    slow_length_2: PositiveInt = 50
    slow_length_3: PositiveInt = 100
    slow_length_4: PositiveInt = 200
    max_pyramid_legs: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # Per-leg fraction: legacy notional_fraction 0.30 / max_pyramid_legs 4.
    order_fraction: PositiveFloat = 0.075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema12QuadPairPyramidFlip(Strategy):
    """EMA12 crosses four slower EMAs with pyramiding flip legs.

    FMZ index 4171 (多重EMA均线交叉趋势跟踪策略Multi-EMA-Crossover-Trend-Following-Strategy.md).
    Executable Pine uses ``crossover(ema12[1], ema_slow[1])`` with ``ema12 > ema_slow`` for
    long and the mirror for short across 26/50/100/200 pairs only (89/144 narrative omitted).
    Each short entry calls ``strategy.exit`` on the paired long id; NETTING maps paired exits to
    full flat before opposite entry. ``pyramiding=4`` → up to ``max_pyramid_legs``
    same-direction legs. Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-18: stance leg must compare current fast vs current slow, not vs prior slow.

    V3 topology: same-event and cross-event pyramid in one netting position. Every leg
    is one exposure-increasing market order sized by the shared managed
    capital-fraction decision (``initial_capital x leverage x order_fraction`` per leg,
    legacy 0.30 / 4 = 0.075) against a fresh Runtime snapshot of current equity, filled
    legs and reserved opening orders. Legs submitted earlier on the same bar are
    excluded from the snapshot and added back at their submitted notional, so each is
    reserved exactly once. Legs are bounded by ``max_pyramid_legs`` with the static
    invariant ``order_fraction x max_pyramid_legs <= max_total_exposure_fraction <= 1``.
    An opposite signal closes the actual position reduce-only first and opens the new
    side's legs only in ``on_position_closed`` once flat with nothing pending.
    Migration-added loss exit: ``stop_loss_pct`` from the actual average fill, checked
    on completed bars; it cancels open orders and latches reduce-only closes until
    actually flat with no pending orders.

    Changelog 2026-09-25: Strategy Refactor V3 per-leg managed sizing, bounded legs,
    close-then-open flip, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema12QuadPairPyramidFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if (
            config.order_fraction * int(config.max_pyramid_legs)
            > config.max_total_exposure_fraction + _ENVELOPE_TOLERANCE
        ):
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_length))
        slow_periods = (
            int(config.slow_length_1),
            int(config.slow_length_2),
            int(config.slow_length_3),
            int(config.slow_length_4),
        )
        self._ema_slows = [ExponentialMovingAverage(p) for p in slow_periods]
        self._fast_hist: list[float] = []
        self._slow_hist: list[list[float]] = [[] for _ in slow_periods]
        self._open_legs = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, int, float] | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        if not in_position:
            self._open_legs = 0
        close = bar.close.as_double()

        position_side = OrderSide.BUY if is_long else OrderSide.SELL if is_short else None
        side = position_side
        legs = self._open_legs if position_side is not None else 0
        new_legs = 0
        reset = False
        for long_sig, short_sig in signals:
            signal = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
            if signal is None:
                continue
            if signal != side:
                # Pine: the opposite entry exits the paired side; legs restart.
                reset = reset or side is not None
                side = signal
                legs = 0
                new_legs = 0
            if legs < int(self.config.max_pyramid_legs):
                legs += 1
                new_legs += 1
        if side is None or new_legs == 0:
            return
        if position_side is not None and (side != position_side or reset):
            # Close the actual position reduce-only first; open only once flat.
            self._open_legs = 0
            self._deferred_entry = (side, new_legs, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_legs(side, new_legs, close)

    def on_position_closed(self, event) -> None:
        flat = self._is_flat()
        if self._exit_pending and flat and not self._has_pending():
            self._exit_pending = False
        if event.instrument_id != self.config.instrument_id:
            return
        if flat:
            self._open_legs = 0
        if self._deferred_entry is None:
            return
        side, legs, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not flat or self._has_pending():
            return
        self._submit_legs(side, legs, price)

    def _submit_legs(self, side: OrderSide, legs: int, price: float) -> None:
        """Submit up to ``legs`` bounded legs; each later leg counts earlier ones once."""
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        prior_legs: list[tuple[str, float]] = []
        for _ in range(legs):
            if self._open_legs >= int(self.config.max_pyramid_legs):
                return
            quantity = self._qty(price, tuple(prior_legs))
            if quantity is None:
                return
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
            self.submit_order(order)
            self._open_legs += 1
            prior_legs.append((str(order.client_order_id), float(quantity) * price * multiplier))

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
        self._deferred_entry = None
        self._open_legs = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self._open_positions()

    def _advance(self, close: float, *, trade: bool) -> list[tuple[bool, bool]] | None:
        self._ema_fast.update_raw(close)
        for ema in self._ema_slows:
            ema.update_raw(close)
        if not self._ema_fast.initialized or not all(e.initialized for e in self._ema_slows):
            return None
        fast = float(self._ema_fast.value)
        slows = [float(e.value) for e in self._ema_slows]
        self._fast_hist.append(fast)
        for i, slow_val in enumerate(slows):
            self._slow_hist[i].append(slow_val)
        if len(self._fast_hist) < 3:
            return None
        signals: list[tuple[bool, bool]] = []
        if trade:
            prev_fast = self._fast_hist[-2]
            prev_slow_vals = [hist[-2] for hist in self._slow_hist]
            prev2_fast = self._fast_hist[-3]
            prev2_slow_vals = [hist[-3] for hist in self._slow_hist]
            for prev_slow, prev2_slow, slow in zip(
                prev_slow_vals, prev2_slow_vals, slows, strict=True
            ):
                long_sig = prev2_fast <= prev2_slow and prev_fast > prev_slow and fast > slow
                short_sig = prev2_fast >= prev2_slow and prev_fast < prev_slow and fast < slow
                signals.append((long_sig, short_sig))
        if not trade:
            return None
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        for ema in self._ema_slows:
            ema.reset()
        self._fast_hist.clear()
        for hist in self._slow_hist:
            hist.clear()
        self._open_legs = 0
        self._exit_pending = False
        self._deferred_entry = None
