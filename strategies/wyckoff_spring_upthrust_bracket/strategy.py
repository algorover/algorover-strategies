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


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._values) >= self.period

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if not self.initialized:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


STRATEGY_SLUG = "wyckoff-spring-upthrust-bracket"


class WyckoffSpringUpthrustBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    accumulation_length: PositiveInt = 32
    distribution_length: PositiveInt = 35
    spring_length: PositiveInt = 10
    upthrust_length: PositiveInt = 20
    stop_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class WyckoffSpringUpthrustBracket(Strategy):
    """Wyckoff accumulation/distribution spring-upthrust entries with percent stops.

    FMZ index 4873 (渐积突破交易策略Gradual-Accumulation-Breakout-Trading-Strategy.md).
    Long when close crosses above ``sma32`` and low crosses above ``sma(low,10)`` in
    the same bar window; close long on distribution+upthrust. Short is symmetric.
    ``strategy.exit`` stop is refreshed each bar at ``close * (1 ± stop_pct/100)``; it is
    checked against the next completed bar's low/high.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal closes
    reduce-only first and opens the new side in ``on_position_closed`` once the account is
    flat with nothing pending. The source close-anchored trailing ``stop_pct`` exit is kept;
    because it is re-anchored every bar it is not a loss bound, so the added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry. Either stop latches reduce-only closes until
    flat with nothing pending.
    """

    def __init__(self, config: WyckoffSpringUpthrustBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0.1 <= config.stop_pct <= 99.99:
            raise ValueError("stop_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._acc_sma = _RollingSma(int(config.accumulation_length))
        self._dist_sma = _RollingSma(int(config.distribution_length))
        self._spring_sma = _RollingSma(int(config.spring_length))
        self._upthrust_sma = _RollingSma(int(config.upthrust_length))
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_acc_sma: float | None = None
        self._prev_dist_sma: float | None = None
        self._prev_spring_sma: float | None = None
        self._prev_upthrust_sma: float | None = None
        self._trail_ref: float | None = None
        self._last_close: float | None = None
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
        signals = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        closing = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if not (closing and signals.get("exit_blocks_entry", False)):
            holds_long = is_long and not closing
            holds_short = is_short and not closing
            if signals["long"] and not holds_long:
                side = OrderSide.BUY
            elif signals["short"] and not holds_short:
                side = OrderSide.SELL
        if in_position and (closing or side is not None):
            # Close reduce-only first; a new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        # Source trailing stop reference: the previous completed signal-bar close.
        self._trail_ref = self._last_close
        self._last_close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        enter_long, exit_long, enter_short, exit_short = signals[:4]
        return {"long": enter_long, "short": enter_short, "exit_long": exit_long, "exit_short": exit_short}

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()

        acc_sma = self._acc_sma.update(close)
        dist_sma = self._dist_sma.update(close)
        spring_sma = self._spring_sma.update(low)
        upthrust_sma = self._upthrust_sma.update(high)

        prev_close = self._prev_close
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_acc = self._prev_acc_sma
        prev_dist = self._prev_dist_sma
        prev_spring = self._prev_spring_sma
        prev_upthrust = self._prev_upthrust_sma

        is_accumulation = False
        is_distribution = False
        is_spring = False
        is_upthrust = False

        if (
            prev_close is not None
            and prev_low is not None
            and prev_high is not None
            and acc_sma is not None
            and dist_sma is not None
            and spring_sma is not None
            and upthrust_sma is not None
            and prev_acc is not None
            and prev_dist is not None
            and prev_spring is not None
            and prev_upthrust is not None
        ):
            is_accumulation = prev_close <= prev_acc and close > acc_sma
            is_distribution = prev_close >= prev_dist and close < dist_sma
            is_spring = prev_low <= prev_spring and low > spring_sma
            is_upthrust = prev_high >= prev_upthrust and high < upthrust_sma

        self._prev_close = close
        self._prev_low = low
        self._prev_high = high
        if acc_sma is not None:
            self._prev_acc_sma = acc_sma
        if dist_sma is not None:
            self._prev_dist_sma = dist_sma
        if spring_sma is not None:
            self._prev_spring_sma = spring_sma
        if upthrust_sma is not None:
            self._prev_upthrust_sma = upthrust_sma

        if not trade or acc_sma is None:
            return None

        enter_long = is_accumulation and is_spring
        exit_long = is_distribution and is_upthrust
        enter_short = is_distribution and is_upthrust
        exit_short = is_accumulation and is_spring
        return (
            enter_long,
            exit_long,
            enter_short,
            exit_short,
            is_accumulation,
            is_distribution,
            is_spring,
            is_upthrust,
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Added percent loss exit from the actual average fill plus the source trailing stop.

        The source stop sits at the previous completed close x (1 -/+ stop_pct / 100) and is
        re-anchored every bar; it is kept, and the entry-anchored ``stop_loss_pct`` bounds the
        loss when closes drift slowly. Restart-safe: the entry stop needs no local state.
        """
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        trail = float(self.config.stop_pct)
        ref = self._trail_ref
        if is_long:
            low = bar.low.as_double() * 100.0
            return low <= entry * (100.0 - pct) or (ref is not None and low <= ref * (100.0 - trail))
        high = bar.high.as_double() * 100.0
        return high >= entry * (100.0 + pct) or (ref is not None and high >= ref * (100.0 + trail))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._acc_sma.reset()
        self._dist_sma.reset()
        self._spring_sma.reset()
        self._upthrust_sma.reset()
        self._prev_close = None
        self._prev_low = None
        self._prev_high = None
        self._prev_acc_sma = None
        self._prev_dist_sma = None
        self._prev_spring_sma = None
        self._prev_upthrust_sma = None
        self._trail_ref = None
        self._last_close = None
        self._exit_pending = False
        self._deferred_entry = None
