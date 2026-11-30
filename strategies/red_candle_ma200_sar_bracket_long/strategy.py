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


STRATEGY_SLUG = "red-candle-ma200-sar-bracket-long"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.0 < config.stop_loss_pct < 1.0:
        raise ValueError("stop_loss_pct must be a fraction in (0, 1)")
    if not 0.0 < config.take_profit_pct:
        raise ValueError("take_profit_pct must be positive")


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._highs.append(high)
            self._lows.append(low)
            self._closes.append(close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        return sar


class RedCandleMa200SarBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 200
    red_candles_min: PositiveInt = 3
    red_candles_max: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.005
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    enable_sar_exit: bool = True
    close_on_sar_close: bool = True
    exit_sma_length: PositiveInt = 5
    enable_sma_exit: bool = True
    enable_doji_exit: bool = True
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RedCandleMa200SarBracketLong(Strategy):
    """Pullback long after consecutive red candles above SMA200 with multi exits.

    FMZ index 3935 (Multi-Indicator-Synergy-Long-Term-Trading-Strategy.md).
    Long when 3–5 consecutive bearish bars print above SMA200; percent SL/TP at
    entry; optional SAR, SMA5 cross-up and doji signal exits. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the account-balance ``notional_fraction``).
    The percent stop/take-profit anchored at the entry bar close are kept; after a
    restart with no local levels they are rebuilt from the position's actual
    ``avg_px_open`` (a net position without a strategy position record is closed).
    Stop/take-profit exits latch (cancel open orders, keep closing reduce-only) until
    actually flat with nothing pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart level rebuild
    and exit latch.
    """

    def __init__(self, config: RedCandleMa200SarBracketLongConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma200 = SimpleMovingAverage(int(config.ma_length))
        self._ma_exit = SimpleMovingAverage(int(config.exit_sma_length))
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._red_count = 0
        self._prev_close: float | None = None
        self._prev_sar: float | None = None
        self._prev_ma_exit: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._sar_cross_history: deque[bool] = deque(maxlen=2)
        self._exit_pending = False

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
        is_long = self.portfolio.is_net_long(trade_id)
        exit_hit = False
        if is_long:
            if self._stop_price <= 0.0 and not self._rebuild_levels():
                exit_hit = True
            elif self._stop_price > 0.0 and low <= self._stop_price:
                exit_hit = True
            elif self._take_profit_price > 0.0 and high >= self._take_profit_price:
                exit_hit = True
        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long):
                self._advance(bar, trade=False)
                return
            is_long = False
        state = self._advance(bar, trade=True)
        if state is None:
            return
        if is_long and state.get("exit"):
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if state.get("entry") and not is_long and not self._has_pending():
            close = bar.close.as_double()
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct))
            self._enter(OrderSide.BUY, close)

    def _rebuild_levels(self) -> bool:
        """Restart path: rebuild stop/take-profit from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct))
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._red_count = self._red_count + 1 if close < open_ else 0
        self._ma200.update_raw(close)
        self._ma_exit.update_raw(close)
        sar = self._sar.update(high, low, close)
        if not self._ma200.initialized or sar is None:
            if sar is not None:
                self._prev_sar = sar
            self._prev_close = close
            if self._ma_exit.initialized:
                self._prev_ma_exit = float(self._ma_exit.value)
            return None

        sar_cross_down = False
        if self._prev_sar is not None and self._prev_close is not None:
            sar_cross_down = _crossed_under(self._prev_close, self._prev_sar, close, sar)
        self._sar_cross_history.append(sar_cross_down)

        ma_exit_val = float(self._ma_exit.value)
        sma_exit = False
        if self._prev_close is not None and self._prev_ma_exit is not None:
            sma_exit = self._prev_close < self._prev_ma_exit and close > ma_exit_val

        doji = abs(open_ - close) <= (high - low) * 0.1
        entry = (
            self._red_count >= int(self.config.red_candles_min)
            and close > float(self._ma200.value)
            and self._red_count < int(self.config.red_candles_max)
        )
        exit_sig = False
        if self.config.enable_sar_exit:
            if self.config.close_on_sar_close and len(self._sar_cross_history) >= 2:
                exit_sig = exit_sig or self._sar_cross_history[-2]
            else:
                exit_sig = exit_sig or sar_cross_down
        if self.config.enable_sma_exit and self._ma_exit.initialized:
            exit_sig = exit_sig or sma_exit
        if self.config.enable_doji_exit:
            exit_sig = exit_sig or doji

        self._prev_close = close
        self._prev_sar = sar
        self._prev_ma_exit = ma_exit_val
        if not trade:
            return {"entry": entry, "exit": exit_sig}
        return {"entry": entry, "exit": exit_sig}

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._red_count = 0
        self._exit_pending = False
        self._stop_price = self._take_profit_price = 0.0
