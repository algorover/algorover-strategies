from __future__ import annotations

from collections import deque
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
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "reversal-volume-atr-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class ReversalVolumeAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 12
    enable_volume_confirmation: bool = True
    volume_ma_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    stop_loss_atr_mult: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class ReversalVolumeAtrBracketFlip(Strategy):
    """AlgoAlpha-style reversal score with optional volume confirm and ATR brackets.

    FMZ index 3933 (Multi-Indicator-Synergistic-Trend-Reversal-Quantitative-Trading-Strategy.md).
    Bull signal when close is below each lookback low (score equals lookback-1) with optional
    volume above SMA(20); bear when close above each lookback high. Brackets at 1.5×ATR stop
    and 2× risk-reward take-profit from entry close. Unused trend MA inputs omitted.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      ``notional_fraction`` 0.3 = ``leverage`` x ``order_fraction``). The entry-anchored
      ATR bracket is kept; a breach cancels open orders and closes reduce-only through
      a persistent latch until flat with nothing pending, with no entry on that bar.
      After a restart the bracket is rebuilt from the actual average entry price and
      the current ATR (or the position is closed through the latch when unavailable).
      Flips close first and open only after ``on_position_closed`` proves the account
      flat.
    """

    def __init__(self, config: ReversalVolumeAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback_period)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._brackets_active = False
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
        close = bar.close.as_double()
        # Bracket levels do not depend on this bar's indicators, so advancing first keeps
        # the indicator state complete even while an exit latch is in progress.
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._brackets_active:
            # Restart without recorded brackets: rebuild from the actual average entry.
            self._restore_brackets(long=is_long)
        exit_hit = in_position and (
            not self._brackets_active or self._bracket_hit(long=is_long, high=high, low=low)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        bull_sig, bear_sig = signals
        if bull_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif bear_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self._clear_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(entry=price, long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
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
        self._clear_brackets()
        return False

    def _restore_brackets(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        if entry > 0.0:
            self._set_brackets(entry=entry, long=long)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _reversal_scores(self, close: float) -> tuple[int, int]:
        highs = list(self._highs)
        lows = list(self._lows)
        bull_score = 0
        bear_score = 0
        for offset in range(len(lows)):
            if close < lows[-(offset + 1)]:
                bull_score += 1
            if close > highs[-(offset + 1)]:
                bear_score += 1
        return bull_score, bear_score

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._atr.update(high, low, close)
        lb = int(self.config.lookback_period)
        if len(self._highs) < lb or len(self._lows) < lb:
            return None
        if self._atr.value is None:
            return None
        bull_score, bear_score = self._reversal_scores(close)
        target = lb - 1
        volume_ok = True
        if self.config.enable_volume_confirmation:
            if len(self._volumes) < self._volumes.maxlen:
                return None
            vol_ma = sum(self._volumes) / len(self._volumes)
            volume_ok = volume > vol_ma
        bull_sig = bull_score == target and volume_ok
        bear_sig = bear_score == target and volume_ok
        if not trade:
            return bull_sig, bear_sig
        return bull_sig, bear_sig

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        atr_val = self._atr.value
        if atr_val is None:
            return
        stop_dist = float(self.config.stop_loss_atr_mult) * atr_val
        take_dist = stop_dist * float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry - stop_dist
            self._take_profit_price = entry + take_dist
        else:
            self._stop_price = entry + stop_dist
            self._take_profit_price = entry - take_dist
        self._brackets_active = True

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if not self._brackets_active:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._brackets_active = False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
