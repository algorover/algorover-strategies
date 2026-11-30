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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


STRATEGY_SLUG = "sma-hl-rsi-atr-breakout-long"


class SmaHlRsiAtrBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length_20: PositiveInt = 20
    sma_length_50: PositiveInt = 50
    rsi_length: PositiveInt = 7
    rsi_level: PositiveFloat = 50.0
    atr_length: PositiveInt = 14
    atr_multiplier_sl: PositiveFloat = 1.5
    atr_multiplier_tp: PositiveFloat = 2.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaHlRsiAtrBreakoutLong(Strategy):
    """Long-only simultaneous high/low SMA and RSI breakout with ATR bracket.

    FMZ index 4187 (Multi-SMA-and-RSI-Crossover-Strategy-with-Dynamic-ATR-based-Take-Profit-and-Stop-Loss.md).
    Buy when close crosses above SMA(high,20), SMA(low,20), SMA(high,50), SMA(low,50),
    and RSI(7) crosses above 50 on the same bar. Exit via ATR stop 1.5× and target 2.5×.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Long only.
    """

    def __init__(self, config: SmaHlRsiAtrBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        len20 = int(config.sma_length_20)
        len50 = int(config.sma_length_50)
        self._highs20: deque[float] = deque(maxlen=len20)
        self._lows20: deque[float] = deque(maxlen=len20)
        self._highs50: deque[float] = deque(maxlen=len50)
        self._lows50: deque[float] = deque(maxlen=len50)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_sma_high20: float | None = None
        self._prev_sma_low20: float | None = None
        self._prev_sma_high50: float | None = None
        self._prev_sma_low50: float | None = None
        self._prev_rsi: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)

        bracket_exit = False
        if in_position and not self._exit_pending:
            if not is_long or (self._stop_price <= 0.0 and not self._restore_bracket()):
                # Unexpected short or a restart without bracket state: exit, never hold unprotected.
                bracket_exit = True
            else:
                bracket_exit = low <= self._stop_price or high >= self._take_profit_price

        buy_signal = self._advance(bar, trade=True)
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if buy_signal and not in_position and not self._has_pending():
            close = bar.close.as_double()
            atr = float(self._atr.value)
            self._stop_price = close - atr * float(self.config.atr_multiplier_sl)
            self._take_profit_price = close + atr * float(self.config.atr_multiplier_tp)
            self._enter(OrderSide.BUY, close)

    def _restore_bracket(self) -> bool:
        """Rebuild a missing bracket from the actual average entry price and current ATR."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self._atr.initialized:
            return False
        atr = float(self._atr.value)
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0 or atr <= 0.0:
            return False
        self._stop_price = entry - atr * float(self.config.atr_multiplier_sl)
        self._take_profit_price = entry + atr * float(self.config.atr_multiplier_tp)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._clear_bracket()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        len20 = int(self.config.sma_length_20)
        len50 = int(self.config.sma_length_50)
        self._highs20.append(high)
        self._lows20.append(low)
        self._highs50.append(high)
        self._lows50.append(low)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        if (
            len(self._highs20) < len20
            or len(self._highs50) < len50
            or not self._rsi.initialized
            or not self._atr.initialized
        ):
            self._store_prev(close, None, None, None, None, None)
            return False

        sma_high20 = sum(self._highs20) / len20
        sma_low20 = sum(self._lows20) / len20
        sma_high50 = sum(self._highs50) / len50
        sma_low50 = sum(self._lows50) / len50
        rsi_val = float(self._rsi.value) * 100.0
        rsi_level = float(self.config.rsi_level)

        prev_close = self._prev_close
        prev_h20 = self._prev_sma_high20
        prev_l20 = self._prev_sma_low20
        prev_h50 = self._prev_sma_high50
        prev_l50 = self._prev_sma_low50
        prev_rsi = self._prev_rsi
        self._store_prev(close, sma_high20, sma_low20, sma_high50, sma_low50, rsi_val)

        if not trade or prev_close is None or prev_h20 is None or prev_rsi is None:
            return False

        return (
            _crossed_over(prev_close, prev_h20, close, sma_high20)
            and _crossed_over(prev_close, prev_l20, close, sma_low20)
            and _crossed_over(prev_close, prev_h50, close, sma_high50)
            and _crossed_over(prev_close, prev_l50, close, sma_low50)
            and _crossed_over(prev_rsi, rsi_level, rsi_val, rsi_level)
        )

    def _store_prev(
        self,
        close: float,
        h20: float | None,
        l20: float | None,
        h50: float | None,
        l50: float | None,
        rsi: float | None,
    ) -> None:
        self._prev_close = close
        self._prev_sma_high20 = h20
        self._prev_sma_low20 = l20
        self._prev_sma_high50 = h50
        self._prev_sma_low50 = l50
        self._prev_rsi = rsi

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
        else:
            self._clear_bracket()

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
        self._highs20.clear()
        self._lows20.clear()
        self._highs50.clear()
        self._lows50.clear()
        self._rsi.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_sma_high20 = None
        self._prev_sma_low20 = None
        self._prev_sma_high50 = None
        self._prev_sma_low50 = None
        self._prev_rsi = None
        self._clear_bracket()
        self._exit_pending = False
