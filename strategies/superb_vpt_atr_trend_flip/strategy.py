from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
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


def _rolling_stdev(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(var)


STRATEGY_SLUG = "superb-vpt-atr-trend-flip"


class SuperbVptAtrTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    shadow_window: PositiveInt = 28
    smooth_length: PositiveInt = 14
    vpt_ema_length: PositiveInt = 10
    supertrend_multiplier: PositiveFloat = 1.0
    supertrend_period: PositiveInt = 10
    reversal_factor: PositiveFloat = 0.05
    long_only: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SuperbVptAtrTrendFlip(Strategy):
    """RafaelZioni SuperB shadow-VPT ATR trend reversal flips.

    FMZ index 5441 (趋势追踪型RafaelZioni动量策略RafaelZioni-Momentum-Trend-Following-Strategy.md).
    SpreadVol shadow series smoothed by EMA, bounded by ATR bands, with hb/lb
    trailing state and ``factor`` reversal threshold. Long on trend 1 after -1;
    short when ``long_only`` is false. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; with ``long_only`` a bearish flip only closes the long. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a signal bar
    breaches the percentage from the actual average entry price, then latches (cancel
    open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SuperbVptAtrTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = int(config.shadow_window)
        smooth = int(config.smooth_length)
        self._cum_spreadvol = 0.0
        self._v_history: deque[float] = deque(maxlen=smooth)
        self._v_residual_history: deque[float] = deque(maxlen=window)
        self._hl_spread_history: deque[float] = deque(maxlen=window)
        self._out_ema = ExponentialMovingAverage(int(config.vpt_ema_length))
        self._atr = AverageTrueRange(int(config.supertrend_period))
        self._bar_count = 0
        self._trend = 0
        self._hb = 0.0
        self._hl = 0.0
        self._lb = 0.0
        self._l1 = 0.0
        self._prev_trend = 0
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
        long_sig, short_sig = self._advance(bar, trade=True)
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
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short and not self.config.long_only:
            side = OrderSide.SELL
        elif short_sig and is_long and self.config.long_only:
            # Long-only bearish flip: close the long, open nothing.
            self.close_all_positions(trade_id, reduce_only=True)
            return
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        hilow = (high - low) * 100.0
        openclose = (close - open_px) * 100.0
        spreadvol = 0.0 if hilow == 0.0 else openclose * (volume / hilow)
        self._cum_spreadvol += spreadvol
        v = self._cum_spreadvol
        self._v_history.append(v)
        smooth = sum(self._v_history) / len(self._v_history) if self._v_history else None
        residual = v - smooth if smooth is not None else None
        if residual is not None:
            self._v_residual_history.append(residual)
        self._hl_spread_history.append(high - low)

        up = dn = None
        if smooth is not None and len(self._v_residual_history) >= int(self.config.shadow_window):
            v_spread = _rolling_stdev(self._v_residual_history)
            price_spread = _rolling_stdev(self._hl_spread_history)
            if v_spread not in (None, 0.0) and price_spread is not None and residual is not None:
                shadow = (residual / v_spread) * price_spread
                out = high + shadow if shadow > 0.0 else low + shadow
                self._out_ema.update_raw(out)

        self._atr.handle_bar(bar)
        if self._out_ema.initialized and self._atr.initialized:
            vpt = float(self._out_ema.value)
            atr = float(self._atr.value)
            mult = float(self.config.supertrend_multiplier)
            up = vpt - mult * atr
            dn = vpt + mult * atr

        long_sig = short_sig = False
        if up is not None and dn is not None:
            prev_trend = self._trend
            factor = float(self.config.reversal_factor)
            if self._bar_count == 0:
                self._hb = up
                self._hl = close
                self._lb = dn
                self._l1 = close
                self._bar_count = 1
            elif self._bar_count == 1:
                prev_hb = self._hb
                if up >= prev_hb:
                    self._hb = up
                    self._hl = close
                    self._trend = 1
                else:
                    self._lb = dn
                    self._l1 = close
                    self._trend = -1
                self._bar_count = 2
            else:
                if prev_trend > 0:
                    self._hl = max(self._hl, close)
                    if up >= self._hb:
                        self._hb = up
                    elif dn < self._hb - self._hb * factor:
                        self._lb = dn
                        self._l1 = close
                        self._trend = -1
                else:
                    self._l1 = min(self._l1, close)
                    if dn <= self._lb:
                        self._lb = dn
                    elif up > self._lb + self._lb * factor:
                        self._hb = up
                        self._hl = close
                        self._trend = 1
            if trade and self._bar_count >= 2:
                long_sig = self._trend == 1 and prev_trend == -1
                short_sig = self._trend == -1 and prev_trend == 1

        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._cum_spreadvol = 0.0
        self._v_history.clear()
        self._v_residual_history.clear()
        self._hl_spread_history.clear()
        self._out_ema.reset()
        self._atr.reset()
        self._bar_count = 0
        self._trend = 0
        self._hb = 0.0
        self._hl = 0.0
        self._lb = 0.0
        self._l1 = 0.0
        self._prev_trend = 0
