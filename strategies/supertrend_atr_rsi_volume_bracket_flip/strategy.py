from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


class _HombrokSuperTrend:
    """Pine SuperTrend variant from FMZ 3979 (hl2 +/- atr mult bands)."""

    def __init__(self, atr_mult: float) -> None:
        self._atr_mult = atr_mult
        self.trend = 1
        self._trend_up = 0.0
        self._trend_down = 0.0
        self._prev_close: float | None = None
        self._prev_upper = 0.0
        self._prev_lower = 0.0
        self._ready = False

    def update(self, high: float, low: float, close: float, atr: float) -> None:
        hl2 = (high + low) / 2.0
        upper_band = hl2 - self._atr_mult * atr
        lower_band = hl2 + self._atr_mult * atr
        if not self._ready:
            self._prev_upper = upper_band
            self._prev_lower = lower_band
            self._trend_up = upper_band
            self._trend_down = lower_band
            self._prev_close = close
            self._ready = True
            return
        prev_close = self._prev_close if self._prev_close is not None else close
        trend_up = max(upper_band, self._prev_upper) if prev_close > self._prev_upper else upper_band
        trend_down = min(lower_band, self._prev_lower) if prev_close < self._prev_lower else lower_band
        if self.trend == -1 and close > trend_down:
            self.trend = 1
        elif self.trend == 1 and close < trend_up:
            self.trend = -1
        self._trend_up = trend_up
        self._trend_down = trend_down
        self._prev_upper = upper_band
        self._prev_lower = lower_band
        self._prev_close = close

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self.trend = 1
        self._trend_up = 0.0
        self._trend_down = 0.0
        self._prev_close = None
        self._prev_upper = 0.0
        self._prev_lower = 0.0
        self._ready = False


STRATEGY_SLUG = "supertrend-atr-rsi-volume-bracket-flip"


class SupertrendAtrRsiVolumeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_mult: PositiveFloat = 3.0
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    volume_ma_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.2
    body_pct_of_atr: PositiveFloat = 0.3
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendAtrRsiVolumeBracketFlip(Strategy):
    """SuperTrend trend with volume, body strength, RSI filter and ATR brackets.

    FMZ index 3979 (Multi-Indicator-Fusion-Automated-Trading-System-SuperTrend-ATR-RSI-
    Dynamic-Risk-Control-Strategy.md). Long when uptrend, volume spike, strong body and
    RSI below overbought; short mirrors in downtrend with RSI above oversold. Stop 1x ATR,
    take profit ``risk_reward_ratio`` x ATR at entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A bracket hit cancels open orders and closes reduce-only
    through a latch that holds until flat with nothing pending; an open position without
    recorded bracket state (e.g. after a restart) is closed through the same latch. An
    opposite signal closes reduce-only first and opens only after ``on_position_closed``
    proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket exit latch with
    restart protection, close-then-open flip.
    """

    def __init__(self, config: SupertrendAtrRsiVolumeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _WilderAtr(int(config.atr_period))
        self._supertrend = _HombrokSuperTrend(float(config.atr_mult))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Brackets use the levels recorded at entry, before this bar updates the ATR.
        exit_hit = in_position and (
            self._stop_price <= 0.0
            or self._take_profit_price <= 0.0
            or not self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
            or self._bracket_hit(long=is_long, high=high, low=low)
        )
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or exit_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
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

    def _enter(self, side: OrderSide, price: float) -> None:
        atr_val = self._atr.value
        if atr_val is None:
            return
        self._set_brackets(price, atr_val, long=side == OrderSide.BUY)
        quantity = self._qty(price)
        if quantity is None:
            self._clear_brackets()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        rr = float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry - atr_val
            self._take_profit_price = entry + atr_val * rr
        else:
            self._stop_price = entry + atr_val
            self._take_profit_price = entry - atr_val * rr

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._volumes.append(volume)
        atr_val = self._atr.update(high, low, close)
        if atr_val is None:
            return None
        self._supertrend.update(high, low, close, atr_val)
        self._rsi.update_raw(close)
        if not (self._supertrend.initialized and self._rsi.initialized):
            return None
        if len(self._volumes) < self._volumes.maxlen:
            return None

        vol_avg = sum(self._volumes) / len(self._volumes)
        vol_ok = volume > vol_avg * float(self.config.volume_multiplier)
        body_size = abs(close - open_px)
        body_ok = body_size > atr_val * float(self.config.body_pct_of_atr)
        rsi_val = float(self._rsi.value) * 100.0
        rsi_buy_ok = rsi_val < float(self.config.rsi_overbought)
        rsi_sell_ok = rsi_val > float(self.config.rsi_oversold)
        is_up = self._supertrend.trend == 1
        is_down = self._supertrend.trend == -1
        long_sig = is_up and vol_ok and body_ok and rsi_buy_ok
        short_sig = is_down and vol_ok and body_ok and rsi_sell_ok
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
        self._volumes.clear()
        self._supertrend.reset()
        self._clear_brackets()
