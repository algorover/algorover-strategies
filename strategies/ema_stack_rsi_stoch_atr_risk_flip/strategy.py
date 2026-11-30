from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, Stochastics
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

STRATEGY_SLUG = "ema-stack-rsi-stoch-atr-risk-flip"


class EmaStackRsiStochAtrRiskFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema8_length: PositiveInt = 8
    ema13_length: PositiveInt = 13
    ema21_length: PositiveInt = 21
    ema34_length: PositiveInt = 34
    ema55_length: PositiveInt = 55
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 4.0
    trail_atr_mult: PositiveFloat = 1.5
    risk_per_trade: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackRsiStochAtrRiskFlip(Strategy):
    """Five-EMA stack with RSI/Stochastic filters, ATR brackets, and trailing stop.

    FMZ index 3858 (Multi-EMA-Trend-Momentum-Trading-Strategy-with-Risk-Management-System.md).
    Long when EMA8>…>EMA55, RSI 40-70, Stoch K<80 from flat; short symmetric. Exit on
    EMA13 vs EMA55 cross, RSI/Stoch extremes, or ATR stop/limit/trail from ``strategy.exit``.
    Pine sizing ``equity * riskPerTrade / (ATR*2)``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only when flat with nothing pending (exits and entries
    never share a bar). The Pine risk sizing (``risk_per_trade`` of ``initial_capital`` lost
    at the ATR stop distance) is kept as a ``strategy_size_multiplier`` <= 1 against the
    managed budget ``initial_capital x leverage x order_fraction``, so a small ATR can no
    longer size above that budget. The ATR stop fixed at entry (with its trail) is the loss
    exit; every exit latches (cancel open orders, keep closing reduce-only) until actually
    flat with nothing pending. A position found without bracket state (restart) gets its
    brackets rebuilt from ``avg_px_open`` and the current ATR; one without a strategy
    position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing with bounded risk multiplier,
    exit latch and restart bracket rebuild.
    """

    def __init__(self, config: EmaStackRsiStochAtrRiskFlipConfig) -> None:
        super().__init__(config)
        lengths = (
            config.ema8_length,
            config.ema13_length,
            config.ema21_length,
            config.ema34_length,
            config.ema55_length,
        )
        if not all(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1)):
            raise ValueError("EMA lengths must be strictly increasing")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        if not 0.0001 <= config.risk_per_trade <= 1.0:
            raise ValueError("risk_per_trade must be between 0.0001 and 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema8 = ExponentialMovingAverage(int(config.ema8_length))
        self._ema13 = ExponentialMovingAverage(int(config.ema13_length))
        self._ema21 = ExponentialMovingAverage(int(config.ema21_length))
        self._ema34 = ExponentialMovingAverage(int(config.ema34_length))
        self._ema55 = ExponentialMovingAverage(int(config.ema55_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.stoch_smooth),
            int(config.stoch_smooth),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._peak_price = 0.0
        self._trough_price = 0.0
        self._trail_offset = 0.0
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        state = self._advance(bar, trade=True)
        if state is None:
            return

        in_position = is_long or is_short
        exit_now = False
        if in_position and not self._exit_pending:
            if not self._bracket_ready():
                # Restart or lost state: rebuild from the actual average entry and current ATR.
                self._rebuild_brackets(long=is_long)
            if not self._bracket_ready():
                exit_now = True
            elif is_long:
                exit_now = (
                    self._manage_long_brackets(high=high, low=low, close=close)
                    or state["exit_long"]
                )
            else:
                exit_now = (
                    self._manage_short_brackets(high=high, low=low, close=close)
                    or state["exit_short"]
                )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or not self._is_flat():
            return

        if not is_long and state["long_entry"]:
            if self._enter(OrderSide.BUY, close):
                self._set_entry_brackets(close=close, long=True)
        elif not is_short and state["short_entry"]:
            if self._enter(OrderSide.SELL, close):
                self._set_entry_brackets(close=close, long=False)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_trade_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _bracket_ready(self) -> bool:
        return self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _rebuild_brackets(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not self._atr.initialized:
            return
        entry = float(positions[0].avg_px_open)
        if entry > 0.0:
            self._set_entry_brackets(close=entry, long=long)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema8.update_raw(close)
        self._ema13.update_raw(close)
        self._ema21.update_raw(close)
        self._ema34.update_raw(close)
        self._ema55.update_raw(close)
        self._rsi.update_raw(close)
        self._stoch.update_raw(high, low, close)
        self._atr.update_raw(high, low, close)
        if not all(
            ema.initialized
            for ema in (
                self._ema8,
                self._ema13,
                self._ema21,
                self._ema34,
                self._ema55,
                self._rsi,
                self._stoch,
                self._atr,
            )
        ):
            return None
        if not trade:
            return None
        rsi = float(self._rsi.value)
        k = float(self._stoch.value_k)
        ema_stack_long = (
            self._ema8.value > self._ema13.value > self._ema21.value > self._ema34.value > self._ema55.value
        )
        ema_stack_short = (
            self._ema8.value < self._ema13.value < self._ema21.value < self._ema34.value < self._ema55.value
        )
        long_rsi = 40.0 < rsi < 70.0
        short_rsi = 30.0 < rsi < 60.0
        long_stoch = k < 80.0
        short_stoch = k > 20.0
        flat = self.portfolio.is_flat(self.config.instrument_id)
        long_entry = ema_stack_long and long_rsi and long_stoch and flat
        short_entry = ema_stack_short and short_rsi and short_stoch and flat
        exit_long = (
            self._ema13.value < self._ema55.value or rsi > 70.0 or k > 95.0
        )
        exit_short = (
            self._ema13.value > self._ema55.value or rsi < 30.0 or k < 5.0
        )
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _set_entry_brackets(self, *, close: float, long: bool) -> None:
        atr = float(self._atr.value)
        stop_dist = float(self.config.stop_atr_mult) * atr
        take_dist = float(self.config.take_profit_atr_mult) * atr
        trail = float(self.config.trail_atr_mult) * atr
        if long:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + take_dist
            self._peak_price = close
            self._trail_active = False
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - take_dist
            self._trough_price = close
            self._trail_active = False
        self._trail_offset = trail

    def _manage_long_brackets(self, *, high: float, low: float, close: float) -> bool:
        if self._take_profit_price > 0.0 and high >= self._take_profit_price:
            return True
        trail = self._trail_offset
        self._peak_price = max(self._peak_price, high)
        trail_stop = self._peak_price - trail
        if trail_stop > self._stop_price:
            self._stop_price = trail_stop
        if self._stop_price > 0.0 and low <= self._stop_price:
            return True
        return False

    def _manage_short_brackets(self, *, high: float, low: float, close: float) -> bool:
        if self._take_profit_price > 0.0 and low <= self._take_profit_price:
            return True
        trail = self._trail_offset
        self._trough_price = min(self._trough_price, low)
        trail_stop = self._trough_price + trail
        if self._stop_price == 0.0 or trail_stop < self._stop_price:
            self._stop_price = trail_stop
        if self._stop_price > 0.0 and high >= self._stop_price:
            return True
        return False

    def _reset_trade_state(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._peak_price = 0.0
        self._trough_price = 0.0
        self._trail_offset = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        multiplier = self._risk_size_multiplier(price)
        if multiplier is None:
            return False
        quantity = self._qty(price, strategy_size_multiplier=multiplier)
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

    def _risk_size_multiplier(self, price: float) -> float | None:
        """Map Pine risk sizing to a multiplier bounded by the managed budget.

        ``risk_per_trade`` of ``initial_capital`` is lost at the ATR stop distance; the
        resulting notional is expressed relative to ``initial_capital x leverage x
        order_fraction`` and capped at 1.
        """
        if not self._atr.initialized or price <= 0.0:
            return None
        stop_distance = float(self.config.stop_atr_mult) * float(self._atr.value)
        if stop_distance <= 0.0:
            return None
        risk_notional_fraction = float(self.config.risk_per_trade) * price / stop_distance
        budget_fraction = float(self.config.leverage) * float(self.config.order_fraction)
        return min(1.0, risk_notional_fraction / budget_fraction)

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                     "strategy_size_multiplier": strategy_size_multiplier,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema8.reset()
        self._ema13.reset()
        self._ema21.reset()
        self._ema34.reset()
        self._ema55.reset()
        self._rsi.reset()
        self._stoch.reset()
        self._atr.reset()
        self._reset_trade_state()
        self._exit_pending = False
