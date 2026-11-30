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

from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DelayedRsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    direction: int = 0
    rsi_length: PositiveInt = 21
    overbought: PositiveFloat = 60.0
    oversold: PositiveFloat = 40.0
    entry_delay: PositiveInt = 15
    use_strategy_close: bool = False
    use_stop_loss: bool = True
    use_trailing_stop: bool = False
    stop_type: str = "ATR Stop"
    swing_lookback: PositiveInt = 10
    swing_perc_increment: PositiveFloat = 0.03
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 3.0
    take_profit_rr: PositiveFloat = 2.0
    allow_direct_reverse: bool = False
    reverse_trades: bool = True
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 90


class DelayedRsiAtrBracketFlip(Strategy):
    """Delayed RSI zone persistence entries with ATR (or swing) bracket.

    FMZ index 4554 (延迟-RSI-交易策略Delayed-RSI-Trading-Strategy.md).
    Pine ``BUY`` / ``SELL`` fire when ``barssince(not OS/OB) == entry_delay``.
    Default ``reverse=true`` maps delayed overbought to long and delayed
    oversold to short. Default stop is frozen ATR×3 from ohlc4 with RR=2;
    trailing and swing stops are config switches. Optional RSI mid-line close
    is off by default. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    ``order_fraction`` replaces Pine percent-of-equity sizing.

    Changelog:
    - 2026-08-19: ``use_strategy_close`` only fires on ``cross(rsi, 50)``
      (cross over), not ``crossunder``.
    """

    def __init__(self, config: DelayedRsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_type not in ("ATR Stop", "Swing Lo/Hi"):
            raise ValueError("unsupported stop_type")
        self._held_bars = 0
        self._exit_pending = False
        self._reverse_side = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        swing = int(config.swing_lookback)
        self._highs: deque[float] = deque(maxlen=swing)
        self._lows: deque[float] = deque(maxlen=swing)
        self._rsi_value: float | None = None
        self._bars_since_not_ob = 0
        self._bars_since_not_os = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_price = 0.0
        self._entry_extreme = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        has_position = is_long or is_short
        if has_position:
            self._held_bars += 1
            high, low = bar.high.as_double(), bar.low.as_double()
            hit = False
            if self.config.use_stop_loss:
                if self.config.use_trailing_stop:
                    self._update_trail(high=high, low=low, is_long=is_long)
                stop = self._trail_price if self.config.use_trailing_stop else self._stop_price
                hit = min(stop, self._take_profit_price) <= 0
                hit = hit or ((low <= stop or high >= self._take_profit_price) if is_long
                              else (high >= stop or low <= self._take_profit_price))
            signal_exit = bool(state and self.config.use_strategy_close and state["rsi_cross_50"])
            if self._exit_pending or hit or signal_exit or self._held_bars >= self.config.max_hold_bars:
                self._exit_pending = True
                self.cancel_all_orders(iid)
                self.close_all_positions(iid, reduce_only=True)
                return
        if self._has_pending():
            return
        if not has_position:
            self._held_bars = 0
            self._exit_pending = False
            self._clear_bracket()
        if state is None:
            return
        long_sig = state["sell"] if self.config.reverse_trades else state["buy"]
        short_sig = state["buy"] if self.config.reverse_trades else state["sell"]
        if self.config.direction > 0:
            short_sig = False
        elif self.config.direction < 0:
            long_sig = False
        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        if has_position:
            opposite = (is_long and side == OrderSide.SELL) or (is_short and side == OrderSide.BUY)
            if opposite and self.config.allow_direct_reverse:
                # Retain the signal until actual closure; never replace old-position protection.
                self._reverse_side = side
                self._exit_pending = True
                self.cancel_all_orders(iid)
                self.close_all_positions(iid, reduce_only=True)
            return
        side = self._reverse_side or side
        if side is not None and self._enter(side, state):
            self._reverse_side = None

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_rsi = self._rsi_value
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._highs.append(high)
        self._lows.append(low)
        if not self._rsi.initialized:
            return None
        rsi = float(self._rsi.value) * 100.0
        self._rsi_value = rsi
        is_ob = rsi > float(self.config.overbought)
        is_os = rsi < float(self.config.oversold)
        if is_ob:
            self._bars_since_not_ob += 1
        else:
            self._bars_since_not_ob = 0
        if is_os:
            self._bars_since_not_os += 1
        else:
            self._bars_since_not_os = 0
        delay = int(self.config.entry_delay)
        rsi_cross_50 = False
        if prev_rsi is not None:
            rsi_cross_50 = prev_rsi <= 50.0 and rsi > 50.0
        return {
            "buy": self._bars_since_not_os == delay,
            "sell": self._bars_since_not_ob == delay,
            "rsi_cross_50": rsi_cross_50,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "ohlc4": (open_px + high + low + close) / 4.0,
        }

    def _arm_bracket(self, state: dict[str, float | bool], *, long: bool) -> bool:
        self._clear_bracket()
        if not bool(self.config.use_stop_loss):
            return True
        stop_type = str(self.config.stop_type)
        entry = float(state["close"])
        rr = float(self.config.take_profit_rr)
        sl = 0.0
        if stop_type == "Swing Lo/Hi":
            lookback = int(self.config.swing_lookback)
            if len(self._highs) < lookback or len(self._lows) < lookback:
                return False
            perc = float(self.config.swing_perc_increment)
            ll = min(self._lows) * (1.0 - perc)
            hh = max(self._highs) * (1.0 + perc)
            sl = ll if long else hh
        elif stop_type == "ATR Stop":
            if not self._atr.initialized:
                return False
            atr = float(self._atr.value) * float(self.config.atr_multiple)
            ohlc4 = float(state["ohlc4"])
            sl = ohlc4 - atr if long else ohlc4 + atr
        else:
            return False
        target = entry + (entry - sl) * rr
        if not (0 < sl < entry < target if long else 0 < target < entry < sl):
            return False
        self._stop_price = sl
        if long:
            self._take_profit_price = entry + (entry - sl) * rr
            self._entry_extreme = float(state["high"])
        else:
            self._take_profit_price = entry - (sl - entry) * rr
            self._entry_extreme = float(state["low"])
        self._trail_price = sl

        return True

    def _update_trail(self, *, high: float, low: float, is_long: bool) -> None:
        if self._stop_price <= 0.0:
            return
        if is_long:
            candidate = high + self._stop_price - self._entry_extreme
            if candidate > self._trail_price:
                self._trail_price = candidate
        else:
            candidate = low + self._stop_price - self._entry_extreme
            if self._trail_price <= 0.0 or candidate < self._trail_price:
                self._trail_price = candidate

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_price = 0.0
        self._entry_extreme = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, state: dict[str, float | bool]) -> bool:
        quantity = self._qty(float(state["close"]))
        if quantity is None:
            return False
        if not self._arm_bracket(state, long=side == OrderSide.BUY):
            return False
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))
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
                strategy_slug="delayed-rsi-atr-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="delayed-rsi-atr-bracket-flip", instrument_id=str(self.config.instrument_id),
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
        self._held_bars = 0
        self._exit_pending = False
        self._reverse_side = None
        self._rsi.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._rsi_value = None
        self._bars_since_not_ob = 0
        self._bars_since_not_os = 0
        self._clear_bracket()
