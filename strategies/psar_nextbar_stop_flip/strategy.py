from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "psar-nextbar-stop-flip"


class _FeBinSar:
    """Pine febin2024 custom Parabolic SAR state (uptrend, EP, SAR, AF, nextBarSAR)."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.sar: float | None = None
        self.af = start
        self.next_bar_sar: float | None = None
        self._bar_index = -1
        self._prev_low = 0.0
        self._prev_high = 0.0
        self._prev_close = 0.0
        self._low_m2 = 0.0
        self._high_m2 = 0.0

    def on_bar(self, high: float, low: float, close: float) -> tuple[bool, float | None]:
        self._bar_index += 1
        if self._bar_index == 0:
            self._prev_low = low
            self._prev_high = high
            self._prev_close = close
            return False, None

        first_trend_bar = False
        sar = self.next_bar_sar
        if self._bar_index == 1:
            if close > self._prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = self._prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = self._prev_high
                prev_ep = low
            first_trend_bar = True
            sar = prev_sar + self._start * (prev_ep - prev_sar)
        elif sar is not None:
            if self.uptrend:
                if sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    sar = max(self.ep if self.ep is not None else high, high)
                    self.ep = low
                    self.af = self._start
            else:
                if sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    sar = min(self.ep if self.ep is not None else low, low)
                    self.ep = high
                    self.af = self._start

        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend:
                if high > self.ep:
                    self.ep = high
                    self.af = min(self.af + self._increment, self._maximum)
            else:
                if low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self._increment, self._maximum)

        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._prev_low)
                if self._bar_index > 1:
                    sar = min(sar, self._low_m2)
            else:
                sar = max(sar, self._prev_high)
                if self._bar_index > 1:
                    sar = max(sar, self._high_m2)

        self.sar = sar
        if sar is not None and self.ep is not None:
            self.next_bar_sar = sar + self.af * (self.ep - sar)
        else:
            self.next_bar_sar = None

        self._low_m2 = self._prev_low
        self._high_m2 = self._prev_high
        self._prev_low = low
        self._prev_high = high
        self._prev_close = close
        ready = self.next_bar_sar is not None and self._bar_index >= 1
        return ready, self.next_bar_sar

    def reset(self) -> None:
        self.__init__(self._start, self._increment, self._maximum)


class PsarNextbarStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PsarNextbarStopFlip(Strategy):
    """Parabolic SAR next-bar stop entries flip with trend side.

    FMZ index 3417 (EMA-Parabolic-Trend-Following-Strategy.md). Executable Pine
    uses custom SAR only: in uptrend arm ``strategy.entry`` short stop at
    ``nextBarSAR`` (ParSE), in downtrend arm long stop (ParLE); EMA plots are
    display-only. Stop trigger approximated on bar high/low touch. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Distinct from ema_parabolic_sar_combination
    (EMA cross + market + tick bracket) and psar_close_cross_flip (SAR/close cross market).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A triggered stop
    against an open position closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance
    from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing
    pending; the SAR keeps updating on those bars without trading.
    """

    def __init__(self, config: PsarNextbarStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = _FeBinSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._armed_stop: float | None = None
        self._armed_side: OrderSide | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if (self._exit_pending or risk_hit) and self._latch_exit(in_position):
            self._advance(bar, trade=False)
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if trade and self._armed_stop is not None and self._armed_side is not None and not self._has_pending():
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            if self._armed_side == OrderSide.BUY and high >= self._armed_stop:
                if is_short:
                    self._flip(OrderSide.BUY, close)
                elif not is_long:
                    self._enter(OrderSide.BUY, close)
            elif self._armed_side == OrderSide.SELL and low <= self._armed_stop:
                if is_long:
                    self._flip(OrderSide.SELL, close)
                elif not is_short:
                    self._enter(OrderSide.SELL, close)

        ready, next_stop = self._engine.on_bar(high, low, close)
        self._prev_close = close
        if not ready or next_stop is None:
            return

        if self._engine.uptrend:
            self._armed_side = OrderSide.SELL
            self._armed_stop = next_stop
        else:
            self._armed_side = OrderSide.BUY
            self._armed_stop = next_stop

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

    def _open_deferred(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self._open_deferred(side, price)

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
        self._engine.reset()
        self._armed_stop = None
        self._armed_side = None
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None
