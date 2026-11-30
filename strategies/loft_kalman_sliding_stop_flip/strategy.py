from __future__ import annotations

import math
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
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "loft-kalman-sliding-stop-flip"


class LoftKalmanSlidingStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kalman_gain: PositiveFloat = 1.0
    stop_percent_max: PositiveFloat = 2.0
    stop_percent_min: PositiveFloat = 0.5
    approach_decrease_step: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LoftKalmanSlidingStopFlip(Strategy):
    """Kalman regime with sliding percent stop line and optional TP bracket.

    FMZ index 4886 (滑行止损策略Loft-Stop-Strategy.md). Pine Kalman filter on close;
    ``long`` bool toggles when price crosses sliding stop band around Kalman line.
    Enter long in bullish regime, short in bearish; ``stoppedOut`` flags block
    re-entry until opposite side fires. TP 1.5% from the entry close.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An entry on a bar that started in
    a position (regime reversal or a same-bar take-profit re-entry) closes
    reduce-only first and opens only in ``on_position_closed`` once flat with no
    pending orders. The source SL input defaulted to 0 (disabled); V3 makes
    ``stop_loss_pct`` a mandatory loss exit measured from the actual average entry
    price on completed bars: it cancels open orders and closes reduce-only, latching
    until actually flat with nothing pending (no entry on that path).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, deferred reversal,
    mandatory stop_loss_pct from avg_px_open and exit latch.
    """

    def __init__(self, config: LoftKalmanSlidingStopFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.01 <= config.stop_percent_min <= config.stop_percent_max < 100.0:
            raise ValueError("require 0.01 <= stop_percent_min <= stop_percent_max < 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._kf: float | None = None
        self._velo = 0.0
        self._regime_long = True
        self._stop_percent = float(config.stop_percent_max)
        self._stop_loss_line = 0.0
        self._prev_regime_long: bool | None = None
        self._stopped_out_long = False
        self._stopped_out_short = False
        self._bracket_tp = 0.0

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
            self._update_kalman_and_stop(bar_close=data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        target_hit = (
            in_position and not stop_hit
            and self._target_hit(is_long=is_long, is_short=is_short, high=high, low=low)
        )

        self._update_kalman_and_stop(bar_close=close)

        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        close_needed = False
        if target_hit:
            self._clear_brackets()
            close_needed = True
            is_long = is_short = False

        buy_signal = self._regime_long and not self._stopped_out_long
        sell_signal = not self._regime_long and not self._stopped_out_short
        entry_side: OrderSide | None = None

        if self.config.allow_long and self.config.allow_short:
            if self._regime_long and buy_signal and not self._has_pending():
                if is_short:
                    close_needed = True
                if not is_long:
                    entry_side = OrderSide.BUY
                self._stopped_out_long = True
                self._stopped_out_short = False
            elif not self._regime_long and sell_signal and not self._has_pending():
                if is_long:
                    close_needed = True
                if not is_short:
                    entry_side = OrderSide.SELL
                self._stopped_out_long = False
                self._stopped_out_short = True
        elif self.config.allow_long:
            if buy_signal and not self._has_pending() and not is_long:
                entry_side = OrderSide.BUY
                self._stopped_out_long = True
            elif sell_signal and is_long:
                close_needed = True
                self._clear_brackets()
                self._stopped_out_long = False
        elif self.config.allow_short:
            if sell_signal and not self._has_pending() and not is_short:
                entry_side = OrderSide.SELL
                self._stopped_out_short = True
            elif buy_signal and is_short:
                close_needed = True
                self._clear_brackets()
                self._stopped_out_short = False

        if entry_side is not None and (is_long or is_short):
            close_needed = True
        if close_needed:
            if entry_side is not None:
                # Open only once actually flat (set before closing: a synchronous
                # fill runs on_position_closed inside close_all_positions).
                self._deferred_entry = (entry_side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_side is not None:
            self._open(entry_side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)
        self._set_brackets(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _update_kalman_and_stop(self, bar_close: float) -> None:
        gain = float(self.config.kalman_gain)
        prev_kf = self._kf if self._kf is not None else bar_close
        dk = bar_close - prev_kf
        smooth = prev_kf + dk * math.sqrt(gain / 10000.0 * 2.0)
        self._velo = self._velo + gain / 10000.0 * dk
        self._kf = smooth + self._velo
        kf = self._kf

        prev_regime = self._regime_long
        prev_stop = self._stop_loss_line

        if self._regime_long:
            stop_line = kf - kf * (self._stop_percent / 100.0)
            if prev_regime and prev_stop > 0.0 and stop_line <= prev_stop:
                stop_line = prev_stop
            elif prev_regime:
                self._stop_percent = max(
                    float(self.config.stop_percent_min),
                    self._stop_percent - float(self.config.approach_decrease_step),
                )
                stop_line = kf - kf * (self._stop_percent / 100.0)
            if kf < stop_line:
                self._regime_long = False
                self._stop_percent = float(self.config.stop_percent_max)
                stop_line = kf + kf * (self._stop_percent / 100.0)
        else:
            stop_line = kf + kf * (self._stop_percent / 100.0)
            if not prev_regime and prev_stop > 0.0 and stop_line >= prev_stop:
                stop_line = prev_stop
            elif not prev_regime:
                self._stop_percent = max(
                    float(self.config.stop_percent_min),
                    self._stop_percent - float(self.config.approach_decrease_step),
                )
                stop_line = kf + kf * (self._stop_percent / 100.0)
            if kf > stop_line:
                self._regime_long = True
                self._stop_percent = float(self.config.stop_percent_max)
                stop_line = kf - kf * (self._stop_percent / 100.0)

        self._stop_loss_line = stop_line

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        if tp <= 0.0:
            self._bracket_tp = 0.0
            return
        if side == OrderSide.BUY:
            self._bracket_tp = entry * (1.0 + tp)
        else:
            self._bracket_tp = entry * (1.0 - tp)

    def _target_hit(self, *, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        if self._bracket_tp <= 0.0:
            return False
        if is_long:
            return high >= self._bracket_tp
        if is_short:
            return low <= self._bracket_tp
        return False

    def _clear_brackets(self) -> None:
        self._bracket_tp = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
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
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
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
        self._kf = None
        self._velo = 0.0
        self._regime_long = True
        self._stop_percent = float(self.config.stop_percent_max)
        self._stop_loss_line = 0.0
        self._prev_regime_long = None
        self._stopped_out_long = False
        self._stopped_out_short = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
