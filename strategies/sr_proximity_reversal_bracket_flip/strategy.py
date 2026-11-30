from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


@dataclass(frozen=True)
class PriorBar:
    open: float
    high: float
    low: float
    close: float


class _Rsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.average_gain is not None and self.average_loss is not None

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            assert self.average_gain is not None and self.average_loss is not None
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        self.value = self._calc()

    def _calc(self) -> float:
        assert self.average_gain is not None and self.average_loss is not None
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        if self.average_gain == 0.0:
            return 0.0
        rs = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = 0.0


def _hammer(prev: PriorBar, open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    return (
        (close - open_) / span <= 0.3
        and (open_ - low) >= 2.0 * (high - close)
        and prev.close < prev.open
    )


def _shooting_star(prev: PriorBar, open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    return (
        (close - open_) / span <= 0.3
        and (high - open_) >= 2.0 * (close - low)
        and prev.close > prev.open
    )


def _bullish_engulfing(prev: PriorBar, open_: float, close: float) -> bool:
    return prev.close < prev.open and close > open_ and close > prev.open and open_ < prev.close


def _bearish_engulfing(prev: PriorBar, open_: float, close: float) -> bool:
    return prev.close > prev.open and close < open_ and close < prev.open and open_ > prev.close


STRATEGY_SLUG = "sr-proximity-reversal-bracket-flip"


class SrProximityReversalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 0.5
    rsi_period: PositiveInt = 2
    rsi_min: float = 30.0
    pivot_lookback: PositiveInt = 2
    proximity_pct: PositiveFloat = 0.5
    ma_period: PositiveInt = 2
    max_hold_bars: PositiveInt = 1
    volume_lookback: PositiveInt = 2
    volume_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SrProximityReversalBracketFlip(Strategy):
    """Support/resistance proximity reversal with pattern, RSI, volume, and bracket exits.

    FMZ index 4661 (支撑阻力增强型动量反转策略-Support-and-Resistance-Enhanced-Momentum-Reversal-Strategy.md).
    Executable Pine: long near rolling support in downtrend with volume spike and hammer,
    engulfing, or bullish RSI divergence; mirrored short at resistance in uptrend; 0.5%
    bracket and max-hold time exit. Source ``period: 2m`` (Binance unsupported) →
    ``1-HOUR-LAST-EXTERNAL``; bar-count lengths rescaled 2m→1h (×2/60, min 2).
    Pine ``adjusted_qty`` replaced by the managed ``order_fraction``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes it reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending
    (the port closed and opened in the same bar). The source bracket (stop/target from the
    entry signal close) and max-hold exit are kept; after a restart an open position gets
    its bracket rebuilt from the actual average entry, and a net position without a
    strategy position record is closed. Bracket and max-hold exits latch (cancel orders,
    reduce-only close) until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: SrProximityReversalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        lookback = int(config.pivot_lookback)
        vol_lb = int(config.volume_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._volumes: deque[float] = deque(maxlen=vol_lb)
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._rsi = _Rsi(int(config.rsi_period))
        self._prev_bar: PriorBar | None = None
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._bars_in_position = 0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position and self._stop_price <= 0.0 and not self._restore_bracket(is_long):
            # Net position without a strategy position record: exit rather than hold unprotected.
            exit_hit = True
        if in_position and not exit_hit:
            exit_hit = self._bracket_hit(high, low) or (
                self._bars_in_position >= int(self.config.max_hold_bars)
            )
        if self._exit_pending or exit_hit:
            if exit_hit:
                self._bars_in_position = 0
                self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or (not long_sig and not short_sig):
            if is_long or is_short:
                self._bars_in_position += 1
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            self._bars_in_position += 1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._ma.update_raw(close)
        self._rsi.update_raw(close)

        prev_bar = self._prev_bar
        prev_close = self._prev_close
        prev_rsi = self._prev_rsi
        self._prev_close = close
        self._prev_rsi = self._rsi.value if self._rsi.initialized else None
        self._prev_bar = PriorBar(open=open_, high=high, low=low, close=close)

        if (
            not self._ma.initialized
            or not self._rsi.initialized
            or len(self._highs) < self._highs.maxlen
            or len(self._lows) < self._lows.maxlen
            or len(self._volumes) < self._volumes.maxlen
            or prev_bar is None
            or prev_close is None
            or prev_rsi is None
            or not trade
        ):
            return False, False

        support = min(self._lows)
        resistance = max(self._highs)
        prox = float(self.config.proximity_pct) / 100.0
        near_support = close >= support * (1.0 - prox) and close <= support * (1.0 + prox)
        near_resistance = close >= resistance * (1.0 - prox) and close <= resistance * (1.0 + prox)
        in_uptrend = close > float(self._ma.value)
        in_downtrend = close < float(self._ma.value)
        avg_volume = sum(self._volumes) / len(self._volumes)
        volume_confirmed = volume > avg_volume * float(self.config.volume_multiplier)

        hammer = _hammer(prev_bar, open_, high, low, close)
        shooting = _shooting_star(prev_bar, open_, high, low, close)
        bull_engulf = _bullish_engulfing(prev_bar, open_, close)
        bear_engulf = _bearish_engulfing(prev_bar, open_, close)
        bull_rsi_div = close < prev_close and self._rsi.value > prev_rsi and self._rsi.value > float(
            self.config.rsi_min
        )
        bear_rsi_div = close > prev_close and self._rsi.value < prev_rsi

        long_sig = (
            near_support
            and in_downtrend
            and volume_confirmed
            and (hammer or bull_engulf or bull_rsi_div)
        )
        short_sig = (
            near_resistance
            and in_uptrend
            and volume_confirmed
            and (shooting or bear_engulf or bear_rsi_div)
        )
        return long_sig, short_sig

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _restore_bracket(self, is_long: bool) -> bool:
        """Rebuild the bracket from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit_price = entry * (1.0 + tp_pct)
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit_price = entry * (1.0 - tp_pct)
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - stop_pct)
            self._take_profit_price = price * (1.0 + tp_pct)
        else:
            self._stop_price = price * (1.0 + stop_pct)
            self._take_profit_price = price * (1.0 - tp_pct)
        self._bars_in_position = 0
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._ma.reset()
        self._rsi.reset()
        self._prev_bar = None
        self._prev_close = None
        self._prev_rsi = None
        self._bars_in_position = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
