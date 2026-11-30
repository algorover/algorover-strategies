from __future__ import annotations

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


STRATEGY_SLUG = "parabolic-sar-stop-reverse-flip"


class _ParabolicSarV4:
    """Pine v4 custom SAR from FMZ index 5418."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._lows: list[float] = []
        self._highs: list[float] = []

    def update(self, high: float, low: float, close: float, close_prev: float) -> tuple[bool, float] | None:
        self._bar_index += 1
        if self._bar_index == 0:
            self._lows.append(low)
            self._highs.append(high)
            return None

        first_trend_bar = False
        self.sar = self.next_bar_sar

        if self._bar_index == 1:
            low_prev = self._lows[0]
            high_prev = self._highs[0]
            if close > close_prev:
                self.uptrend = True
                self.ep = high
                prev_sar = low_prev
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = high_prev
                prev_ep = low
            first_trend_bar = True
            self.sar = prev_sar + self.start * (prev_ep - prev_sar)
        elif self.uptrend:
            if self.sar > low:
                first_trend_bar = True
                self.uptrend = False
                self.sar = max(self.ep, high)
                self.ep = low
                self.af = self.start
        else:
            if self.sar < high:
                first_trend_bar = True
                self.uptrend = True
                self.sar = min(self.ep, low)
                self.ep = high
                self.af = self.start

        if not first_trend_bar:
            if self.uptrend:
                if high > self.ep:
                    self.ep = high
                    self.af = min(self.af + self.increment, self.maximum)
            elif low < self.ep:
                self.ep = low
                self.af = min(self.af + self.increment, self.maximum)

        if self.uptrend:
            self.sar = min(self.sar, self._lows[-1])
            if self._bar_index > 1:
                self.sar = min(self.sar, self._lows[-2])
        else:
            self.sar = max(self.sar, self._highs[-1])
            if self._bar_index > 1:
                self.sar = max(self.sar, self._highs[-2])

        self.next_bar_sar = self.sar + self.af * (self.ep - self.sar)
        self._lows.append(low)
        self._highs.append(high)
        if len(self._lows) > 3:
            self._lows.pop(0)
            self._highs.pop(0)

        if self._bar_index < 2:
            return None
        return self.uptrend, self.next_bar_sar

    def reset(self) -> None:
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = self.start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._lows.clear()
        self._highs.clear()


class ParabolicSarStopReverseFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ParabolicSarStopReverseFlip(Strategy):
    """Parabolic SAR stop-and-reverse long/short flip.

    FMZ index 5418 (Parabolic-SAR-Trend-Tracking-Stop-Loss-Reversal-Strategy.md).
    Pine v4 custom SAR: when ``uptrend`` place short stop at ``nextBarSAR``; else long
    stop at ``nextBarSAR``. Default SL/TP inputs are disabled in Pine. Source
    ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A SAR stop hit against an open position closes it reduce-only
    first and opens the new side only in ``on_position_closed`` once flat with nothing
    pending. The source always holds a position and exits only on the opposite SAR stop hit,
    so ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position record
    is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: ParabolicSarStopReverseFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _ParabolicSarV4(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._prev_close: float | None = None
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
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["long"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        close_prev = close if self._prev_close is None else self._prev_close
        state = self._sar.update(high, low, close, close_prev)
        self._prev_close = close
        if state is None:
            return None

        uptrend, next_bar_sar = state
        long_hit = not uptrend and high >= next_bar_sar
        short_hit = uptrend and low <= next_bar_sar
        if not trade:
            return None
        return {"long": long_hit, "short": short_hit}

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
        self._sar.reset()
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None
