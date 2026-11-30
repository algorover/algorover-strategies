from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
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

STRATEGY_SLUG = "volume-spike-rsi-atr-bracket"


class VolumeSpikeRsiAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 70.0
    volume_lookback: PositiveInt = 20
    volume_spike_mult: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VolumeSpikeRsiAtrBracket(Strategy):
    """Volume-spike plus RSI extreme candle entries with ATR risk-reward brackets.

    FMZ index 4602 (Volume-Spike-and-RSI-Enhanced-Trading-Strategy.md). Long when
    volume > 1.5× SMA(volume, 20), RSI < 30, and close > open. Short when volume
    spike, RSI > 70, and close < open. Stop is ``low - ATR(14)`` (long) or
    ``high + ATR(14)`` (short); take-profit uses risk-reward 2.0 from close vs
    stop, frozen at the signal bar. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces default equity qty.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The frozen signal-bar ATR stop is kept as the loss exit. Stop and take-profit hits,
    and a position without a recorded bracket (restart), cancel open orders and close
    reduce-only through a persistent latch until flat with nothing pending; no entry on
    that bar. An opposite signal closes first and opens the new side (with its bracket)
    only after ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: VolumeSpikeRsiAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._vol_sma = SimpleMovingAverage(int(config.volume_lookback))
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # A position without a recorded bracket (e.g. after a restart) cannot rebuild the
        # signal-bar ATR stop, so it is closed through the exit latch instead.
        exit_now = in_position and (
            self._stop_price <= 0.0 or self._bracket_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_now:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        long_sig = bool(state["long_sig"])
        short_sig = bool(state["short_sig"])
        if long_sig and not is_long:
            self._open(OrderSide.BUY, close, *self._levels(state, long=True), opposite_open=is_short)
        elif short_sig and not is_short:
            self._open(OrderSide.SELL, close, *self._levels(state, long=False), opposite_open=is_long)

    def _open(
        self, side: OrderSide, price: float, stop: float, take_profit: float, *, opposite_open: bool,
    ) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price, stop, take_profit)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop, take_profit, opposite_open=False)

    def _levels(self, state: dict[str, float | bool], *, long: bool) -> tuple[float, float]:
        close = float(state["close"])
        atr_val = float(state["atr"])
        rr = float(self.config.risk_reward_ratio)
        if long:
            sl = float(state["low"]) - atr_val
            return sl, close + (close - sl) * rr
        sl = float(state["high"]) + atr_val
        return sl, close - (sl - close) * rr

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if is_long:
            return (self._stop_price > 0.0 and low <= self._stop_price) or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        return (self._stop_price > 0.0 and high >= self._stop_price) or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._vol_sma.update_raw(volume)
        if not self._rsi.initialized or not self._atr.initialized or not self._vol_sma.initialized:
            return None
        rsi_val = float(self._rsi.value) * 100.0
        atr_val = float(self._atr.value)
        vol_avg = float(self._vol_sma.value)
        volume_spike = volume > vol_avg * float(self.config.volume_spike_mult)
        long_sig = volume_spike and rsi_val < float(self.config.oversold) and close > open_px
        short_sig = volume_spike and rsi_val > float(self.config.overbought) and close < open_px
        if not trade:
            return {
                "long_sig": False,
                "short_sig": False,
                "close": close,
                "high": high,
                "low": low,
                "atr": atr_val,
            }
        return {
            "long_sig": long_sig,
            "short_sig": short_sig,
            "close": close,
            "high": high,
            "low": low,
            "atr": atr_val,
        }

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._exit_pending = False
        self._deferred_entry = None
        self._rsi.reset()
        self._atr.reset()
        self._vol_sma.reset()
        self._clear_bracket()
