from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._gain = _WilderRma(length)
        self._loss = _WilderRma(length)
        self._prev_close: float | None = None
        self.value = 50.0
        self._initialized = False

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        delta = close - self._prev_close
        self._prev_close = close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        avg_gain = self._gain.update(gain)
        avg_loss = self._loss.update(loss)
        if avg_gain is None or avg_loss is None:
            return None
        if avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = avg_gain / avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        self._initialized = True
        return self.value

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._gain.reset()
        self._loss.reset()
        self._prev_close = None
        self.value = 50.0
        self._initialized = False


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._rma = _WilderRma(length)
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        self.value = self._rma.update(tr)
        return self.value

    def reset(self) -> None:
        self._rma.reset()
        self._prev_close = None
        self.value = None


STRATEGY_SLUG = "market-structure-choch-bos-bracket-flip"


class MarketStructureChochBosBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    choch_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    atr_multiplier_sl: PositiveFloat = 2.0
    atr_multiplier_tp: PositiveFloat = 3.0
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    volume_sma_period: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.2
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MarketStructureChochBosBracketFlip(Strategy):
    """CHoCH plus BOS entries with RSI/volume filters and ATR brackets.

    FMZ index 4433 (市场结构摆动交易策略-Market-Structure-Swing-Trading-Strategy.md).
    Pine long on bullish BOS with RSI oversold and high volume; short on bearish
    BOS with RSI overbought and high volume. ``strategy.exit`` ATR stop/limit
    armed at entry only. Source ``period: 1d`` on ``1-DAY-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces Pine 5% equity sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Brackets are armed only when an entry is submitted. An
    opposite entry closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. A bracket
    hit cancels open orders and closes reduce-only, latching until flat with nothing
    pending. After a restart, an open position without bracket state gets its brackets
    rebuilt from the actual average entry price and the current ATR, or is latch-closed
    when that is impossible.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket restart rebuild and exit latch.
    Changelog 2026-08-19: stop refreshing ATR brackets each bar; Pine only calls
    ``strategy.exit`` on entry bars.
    """

    def __init__(self, config: MarketStructureChochBosBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier_sl < 0.1:
            raise ValueError("atr_multiplier_sl must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_period))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._atr = _WilderAtr(int(config.atr_period))
        self._topy: float | None = None
        self._btmy: float | None = None
        self._top_crossed = False
        self._btm_crossed = False
        self._os = 0
        self._prev_os = 0
        self._structure_max = 0.0
        self._structure_min = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        bracket_exit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not self._restore_brackets(is_long=is_long):
                bracket_exit = True
            elif is_long:
                bracket_exit = low <= self._stop_price or high >= self._take_profit_price
            else:
                bracket_exit = high >= self._stop_price or low <= self._take_profit_price
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        atr_val = signals["atr"]
        if signals["long_entry"]:
            side = OrderSide.BUY
        elif signals["short_entry"]:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if atr_val is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, float(atr_val))
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        self._enter(side, close, float(atr_val))

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr_val)

    def _restore_brackets(self, *, is_long: bool) -> bool:
        """Rebuild missing brackets from the actual average entry price and current ATR."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr_val = self._atr.value
        if not positions or atr_val is None or atr_val <= 0.0:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry, float(atr_val))
        return True

    def _arm_brackets(self, side: OrderSide, price: float, atr_val: float) -> None:
        sl = atr_val * float(self.config.atr_multiplier_sl)
        tp = atr_val * float(self.config.atr_multiplier_tp)
        if side == OrderSide.BUY:
            self._stop_price, self._take_profit_price = price - sl, price + tp
        else:
            self._stop_price, self._take_profit_price = price + sl, price - tp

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
        self._clear_brackets()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None] | None:
        del trade
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        length = int(self.config.choch_period)

        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        rsi_val = self._rsi.update(close)
        atr_val = self._atr.update(high, low, close)

        if len(self._highs) < length + 1 or not self._rsi.initialized or atr_val is None:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        recent_upper = max(highs[-length:])
        recent_lower = min(lows[-length:])
        pivot_high = highs[-(length + 1)]
        pivot_low = lows[-(length + 1)]

        if pivot_high > recent_upper:
            self._topy = pivot_high
            self._top_crossed = False
        if pivot_low < recent_lower:
            self._btmy = pivot_low
            self._btm_crossed = False

        if self._topy is not None and close > self._topy and not self._top_crossed:
            self._os = 1
            self._top_crossed = True
        if self._btmy is not None and close < self._btmy and not self._btm_crossed:
            self._os = 0
            self._btm_crossed = True

        if self._os != self._prev_os:
            self._structure_max = high
            self._structure_min = low
        self._prev_os = self._os

        bullish_bos = close > self._structure_max and self._os == 1
        bearish_bos = close < self._structure_min and self._os == 0

        vol_avg = sum(self._volumes) / len(self._volumes) if self._volumes else 0.0
        high_volume = volume > vol_avg * float(self.config.volume_multiplier)
        assert rsi_val is not None

        long_entry = bullish_bos and rsi_val < float(self.config.rsi_oversold) and high_volume
        short_entry = bearish_bos and rsi_val > float(self.config.rsi_overbought) and high_volume

        return {
            "atr": atr_val,
            "long_entry": long_entry,
            "short_entry": short_entry,
        }

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr_val: float) -> None:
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
        self._arm_brackets(side, price, atr_val)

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
        self._rsi.reset()
        self._atr.reset()
        self._topy = self._btmy = None
        self._top_crossed = False
        self._btm_crossed = False
        self._os = 0
        self._prev_os = 0
        self._structure_max = 0.0
        self._structure_min = 0.0
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_brackets()
