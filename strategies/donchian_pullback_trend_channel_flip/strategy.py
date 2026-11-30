from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-pullback-trend-channel-flip"


def _pct_stop_hit(avg_entry: float | None, high: float, low: float, pct: float, *, is_long: bool) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class DonchianPullbackTrendChannelFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    pullback_pct: PositiveFloat = 0.5
    trend_ma_length: PositiveInt = 50
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianPullbackTrendChannelFlip(Strategy):
    """Donchian pullback trigger entries with trend SMA filter and channel brackets.

    FMZ index 5794 (黄金分割式均值回归趋势交易策略Golden-Ratio-Mean-Reversion-Trend-Trading-Strategy.md).
    Executable Pine: touch channel rails to arm long/short, enter on trigger cross with
    ``close`` vs ``sma(close, trend_filter_len)`` filter; bracket exit at rolling channel
    rails. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-21 review: always run ``_advance`` before pending gate so channel state updates
    every bar; pending only blocks new entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the old side is live. The channel-rail
    bracket exits need the close to sit on a 20-bar extreme, so the added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing, no entries) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DonchianPullbackTrendChannelFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.pullback_pct > 1.0:
            raise ValueError("pullback_pct must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        channel_len = int(config.channel_length)
        trend_len = int(config.trend_ma_length)
        self._highs: deque[float] = deque(maxlen=channel_len)
        self._lows: deque[float] = deque(maxlen=channel_len)
        self._trend_closes: deque[float] = deque(maxlen=trend_len)
        self._low_ref = 0.0
        self._high_ref = 0.0
        self._long_ok = False
        self._short_ok = False
        self._long_ok2 = False
        self._prev_long_ok = False
        self._prev_short_ok = False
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

        enter_long, enter_short, exit_long, exit_short = self._advance(bar, trade=True)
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

        if exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if exit_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if self._has_pending():
            return

        if enter_long and self.config.allow_long:
            if is_long:
                return
            side = OrderSide.BUY
            self._long_ok = False
        elif enter_short and self.config.allow_short:
            if is_short:
                return
            side = OrderSide.SELL
            self._short_ok = False
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        # A net position without a strategy position record fails closed.
        avg = float(positions[0].avg_px_open) if positions else None
        return _pct_stop_hit(avg, high, low, float(self.config.stop_loss_pct), is_long=is_long)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _channel(self) -> tuple[float, float] | None:
        length = int(self.config.channel_length)
        if len(self._highs) < length or len(self._lows) < length:
            return None
        return max(self._highs), min(self._lows)

    def _trend(self) -> float | None:
        length = int(self.config.trend_ma_length)
        if len(self._trend_closes) < length:
            return None
        return sum(self._trend_closes) / length

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_long_ok = self._prev_long_ok
        prev_short_ok = self._prev_short_ok

        self._highs.append(high)
        self._lows.append(low)
        self._trend_closes.append(close)

        channel = self._channel()
        trend = self._trend()
        enter_long = enter_short = exit_long = exit_short = False

        if channel is not None and trend is not None:
            upper_band, lower_band = channel
            if low <= lower_band:
                self._low_ref = low
                self._long_ok = False
                self._short_ok = True
                self._long_ok2 = False
            if high >= upper_band:
                self._high_ref = high
                self._long_ok = True
                self._short_ok = False
                self._long_ok2 = True

            span = self._high_ref - self._low_ref
            trigger = (
                self._high_ref - float(self.config.pullback_pct) * span
                if self._long_ok2
                else self._low_ref + float(self.config.pullback_pct) * span
            )

            if trade and prev_close is not None:
                cross_up = prev_close <= trigger and close > trigger
                cross_dn = prev_close >= trigger and close < trigger
                enter_long = (
                    self.config.allow_long
                    and prev_long_ok
                    and self._long_ok
                    and cross_up
                    and close > trend
                )
                enter_short = (
                    self.config.allow_short
                    and prev_short_ok
                    and self._short_ok
                    and cross_dn
                    and close < trend
                )
                if self.portfolio.is_net_long(self.config.instrument_id):
                    exit_long = close <= lower_band or close >= upper_band
                if self.portfolio.is_net_short(self.config.instrument_id):
                    exit_short = close >= upper_band or close <= lower_band

        self._prev_long_ok = self._long_ok
        self._prev_short_ok = self._short_ok
        self._prev_close = close
        return enter_long, enter_short, exit_long, exit_short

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
        self._highs.clear()
        self._lows.clear()
        self._trend_closes.clear()
        self._low_ref = 0.0
        self._high_ref = 0.0
        self._long_ok = False
        self._short_ok = False
        self._long_ok2 = False
        self._prev_long_ok = False
        self._prev_short_ok = False
        self._prev_close = None
