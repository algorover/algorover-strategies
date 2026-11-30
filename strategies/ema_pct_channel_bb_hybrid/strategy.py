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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def pine_rma(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    return (value + (length - 1) * prev) / length


STRATEGY_SLUG = "ema-pct-channel-bb-hybrid"


class EmaPctChannelBbHybridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 100
    inside_channel_pct: PositiveFloat = 1.0
    outside_channel_pct: PositiveFloat = 2.0
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.75
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaPctChannelBbHybrid(Strategy):
    """EMA percent channel with Bollinger mean-reversion and trend stop entries.

    FMZ index 3656 (Trend-Following-Strategy-Based-on-Channel-Breakouts.md).
  Executable Pine combines: (1) BB cross entries inside EMA channel bands with
    ATR/BB bracket exits; (2) buy-stop/sell-stop entries at inner channel when
    price stays on one side for two bars; (3) trend closes on opposite BB cross.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-17: initial port; buy-stop entries approximated via bar high/low touch.
    Changelog 2026-08-17 review: BB bracket exits use bar high/low touch like Pine limits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only when the account is flat with no pending orders.
    The source ATR stop is anchored to the current bar's own low/high, so it is kept but
    is not a loss exit; the added ``stop_loss_pct`` loss exit (not in the source) is
    measured from the actual average entry price (``avg_px_open``) on completed bars.
    Position side is read from the portfolio, so exits also cover a position found after
    a restart. A stop hit cancels open orders and latches reduce-only closing until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, portfolio-derived side,
    stop_loss_pct loss exit, exit latch and on_stop reduce-only shutdown.
    """

    def __init__(self, config: EmaPctChannelBbHybridConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._ema: float | None = None
        self._atr_rma: float | None = None
        self._prev_close: float | None = None
        self._prev_lower_bb: float | None = None
        self._prev_upper_bb: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
        state = self._advance(bar, trade=False)
        if state is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if is_long:
            if low <= state["long_stop"] or high >= state["upper_bb"]:
                self._close_position()
        elif is_short:
            if high >= state["short_stop"] or low <= state["lower_bb"]:
                self._close_position()

        if self._has_pending():
            return

        if state["mr_long_close"] and is_long:
            self._close_position()
        elif state["mr_short_close"] and is_short:
            self._close_position()
        elif state["trend_long_close"] and is_long:
            self._close_position()
        elif state["trend_short_close"] and is_short:
            self._close_position()

        # Open only when actually flat with no pending (closing) orders.
        if not self._is_flat() or self._has_pending():
            return
        if state["mr_long"]:
            self._open(OrderSide.BUY, close)
        elif state["mr_short"]:
            self._open(OrderSide.SELL, close)
        elif state["trend_long_stop"] and high >= state["upper_inner"]:
            self._open(OrderSide.BUY, max(close, state["upper_inner"]))
        elif state["trend_short_stop"] and low <= state["lower_inner"]:
            self._open(OrderSide.SELL, min(close, state["lower_inner"]))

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._ema = ema_next(self._ema, close, int(self.config.ema_length))

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._atr_rma = pine_rma(self._atr_rma, tr, int(self.config.atr_period))

        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len or self._ema is None or self._atr_rma is None:
            self._prev_close = close
            return None

        sma = sum(self._closes) / bb_len
        variance = sum((c - sma) ** 2 for c in self._closes) / bb_len
        stdev = variance**0.5
        upper_bb = sma + float(self.config.bb_multiplier) * stdev
        lower_bb = sma - float(self.config.bb_multiplier) * stdev

        ema = self._ema
        inside = (float(self.config.inside_channel_pct) * ema) / 100.0
        outside = (float(self.config.outside_channel_pct) * ema) / 100.0
        upper_inner = ema + inside
        lower_inner = ema - inside
        upper_outer = ema + outside
        lower_outer = ema - outside

        mr_long = False
        mr_short = False
        mr_long_close = False
        mr_short_close = False
        trend_long_close = False
        trend_short_close = False
        if self._prev_close is not None and self._prev_lower_bb is not None and self._prev_upper_bb is not None:
            mr_long = (
                crossed_over(self._prev_close, self._prev_lower_bb, close, lower_bb)
                and close < lower_inner
                and close > lower_outer
            )
            mr_short = (
                crossed_under(self._prev_close, self._prev_upper_bb, close, upper_bb)
                and close > upper_inner
                and close < upper_outer
            )
            mr_long_close = crossed_under(self._prev_close, lower_outer, close, lower_outer)
            mr_short_close = crossed_over(self._prev_close, upper_outer, close, upper_outer)
            trend_long_close = crossed_under(self._prev_close, upper_bb, close, upper_bb)
            trend_short_close = crossed_over(self._prev_close, lower_bb, close, lower_bb)

        prev_close2 = self._prev_close
        trend_long_stop = (
            prev_close2 is not None
            and close < upper_inner
            and prev_close2 < upper_inner
        )
        trend_short_stop = (
            prev_close2 is not None
            and close > lower_inner
            and prev_close2 > lower_inner
        )

        atr_mult = float(self.config.atr_multiplier)
        long_stop = low - self._atr_rma * atr_mult
        short_stop = high + self._atr_rma * atr_mult

        self._prev_close = close
        self._prev_lower_bb = lower_bb
        self._prev_upper_bb = upper_bb

        return {
            "mr_long": mr_long,
            "mr_short": mr_short,
            "mr_long_close": mr_long_close,
            "mr_short_close": mr_short_close,
            "trend_long_close": trend_long_close,
            "trend_short_close": trend_short_close,
            "trend_long_stop": trend_long_stop,
            "trend_short_stop": trend_short_stop,
            "upper_inner": upper_inner,
            "lower_inner": lower_inner,
            "upper_bb": upper_bb,
            "lower_bb": lower_bb,
            "long_stop": long_stop,
            "short_stop": short_stop,
        }

    def _open(self, side: OrderSide, price: float) -> None:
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

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema = None
        self._atr_rma = None
        self._prev_close = None
        self._prev_lower_bb = None
        self._prev_upper_bb = None
        self._exit_pending = False
        self._deferred_entry = None
