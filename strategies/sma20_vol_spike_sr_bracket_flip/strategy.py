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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma20-vol-spike-sr-bracket-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.01 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
    if not config.take_profit_pct < 100.0:
        raise ValueError("take_profit_pct must be below 100")


class Sma20VolSpikeSrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 20
    volume_lookback: PositiveInt = 10
    range_lookback: PositiveInt = 10
    support_lookback: PositiveInt = 20
    support_proximity_pct: PositiveFloat = 0.46
    stop_loss_pct: PositiveFloat = 0.46
    take_profit_pct: PositiveFloat = 0.92
    volume_spike_mult: PositiveFloat = 1.5
    range_spike_mult: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class Sma20VolSpikeSrBracketFlip(Strategy):
    """SMA, volume spike, and support-touch bracket flip.

    FMZ index 5745 (Advanced-Automated-Trading-System-Multi-indicator-Momentum-and-Support-Resistance-Trend-Analysis.md).
    Long near rolling support with bullish candle and volume spike; short below SMA with
    large bearish candle and volume spike. Pine fixed ETH support/resistance and point
    brackets converted to percent offsets (100/21662.5 ETH reference). Rolling low replaces
    fixed support level. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-21: Fix REAL_BUG — set bracket prices on the entry bar.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. While positioned the percent brackets are re-derived from
    the actual ``avg_px_open`` (restart-safe); a touch cancels open orders and closes
    reduce-only through a persistent latch until flat with nothing pending, and a net
    position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip and
    exit latch.
    """

    def __init__(self, config: Sma20VolSpikeSrBracketFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._avg_volume = SimpleMovingAverage(int(config.volume_lookback))
        self._avg_range = SimpleMovingAverage(int(config.range_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.support_lookback))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        bracket_exit = False
        if in_position:
            entry = self._average_entry()
            if entry > 0.0:
                sl = float(self.config.stop_loss_pct) / 100.0
                tp = float(self.config.take_profit_pct) / 100.0
                if is_long:
                    self._stop_price = entry * (1.0 - sl)
                    self._take_profit_price = entry * (1.0 + tp)
                else:
                    self._stop_price = entry * (1.0 + sl)
                    self._take_profit_price = entry * (1.0 - tp)
            # No strategy position record: exit rather than hold an unprotected position.
            bracket_exit = entry <= 0.0 or self._bracket_hit(high, low, is_long)
        if bracket_exit:
            self._stop_price = self._take_profit_price = 0.0
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on that path.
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

    def _open(self, side: OrderSide, close: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._enter(side, close)
        if side == OrderSide.BUY:
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
        else:
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        candle_range = high - low
        self._ma.update_raw(close)
        self._avg_volume.update_raw(volume)
        self._avg_range.update_raw(candle_range)
        self._lows.append(low)
        if (
            not self._ma.initialized
            or not self._avg_volume.initialized
            or not self._avg_range.initialized
            or len(self._lows) < self._lows.maxlen
        ):
            return False, False
        if not trade:
            return False, False

        support = min(self._lows)
        proximity = float(self.config.support_proximity_pct) / 100.0
        near_support = close <= support * (1.0 + proximity)
        volume_spike = volume > float(self._avg_volume.value) * float(self.config.volume_spike_mult)
        large_range = candle_range > float(self._avg_range.value) * float(self.config.range_spike_mult)
        bullish = close > open_
        bearish = close < open_
        long_sig = near_support and bullish and volume_spike
        short_sig = close < float(self._ma.value) and large_range and volume_spike and bearish
        return long_sig, short_sig

    def _bracket_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            if self._stop_price > 0.0 and low <= self._stop_price:
                return True
            return self._take_profit_price > 0.0 and high >= self._take_profit_price
        if self._stop_price > 0.0 and high >= self._stop_price:
            return True
        return self._take_profit_price > 0.0 and low <= self._take_profit_price

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        pos = positions[0]
        return float(pos.avg_px_open) if pos.avg_px_open else 0.0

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
        self._lows.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
