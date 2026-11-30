from __future__ import annotations

from datetime import timedelta
from math import exp

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quantum-ema-rsi-prob-bracket-flip"


class PineRsi:
    """Pine-compatible RSI on 0-100 scale."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        change = close - self._prev_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self.period:
                self._avg_gain = sum(self._gains) / self.period
                self._avg_loss = sum(self._losses) / self.period
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_gain is not None and self._avg_loss is not None:
            if self._avg_loss == 0.0:
                self.value = 100.0
            elif self._avg_gain == 0.0:
                self.value = 0.0
            else:
                ratio = self._avg_gain / self._avg_loss
                self.value = 100.0 - 100.0 / (1.0 + ratio)
        self._prev_close = close


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + exp(-x))


class QuantumEmaRsiProbBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 9
    ema_mid_length: PositiveInt = 19
    ema_long_length: PositiveInt = 55
    atr_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    k_factor: PositiveFloat = 0.1
    trend_prob_bull: PositiveFloat = 0.6
    trend_prob_bear: PositiveFloat = 0.4
    entry_prob_long: PositiveFloat = 0.55
    entry_prob_short: PositiveFloat = 0.45
    take_profit_atr_mult: PositiveFloat = 1.5
    decay_cycle: PositiveInt = 50
    decay_rate: PositiveFloat = 0.02
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuantumEmaRsiProbBracketFlip(Strategy):
    """Sigmoid EMA/RSI probability entries with ATR time-decay brackets.

    FMZ index 5591 (Quantum-Inspired-Probability-Trend-Trading-Strategy-EMA-RSI-Based-Quantitative-Model.md).
    Long when sigmoid(k*(rsi-50))>0.55 and sigmoid(k*(ema9-ema55))>0.6; short mirrored below
    0.45/0.4. Brackets use ``atr/decayFactor`` stop and ``atr*1.5/decayFactor`` take-profit where
    ``decayFactor=exp(-0.02*(bar_index%50))``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-21: ``bar_index`` counts trade bars only (starts at -1, increment
    when ``trade=True``) so ``bar_index % decay_cycle`` matches Pine at backtest open;
    ``_advance`` always runs even when orders are pending.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The entry-fixed
    ATR bracket is the loss exit; a position without bracket state (e.g. after a restart)
    rebuilds it from the actual average entry with the current ATR, or is closed when ATR
    is not ready; a net position without a strategy position record is closed. Bracket
    exits latch until flat with nothing pending.
    """

    def __init__(self, config: QuantumEmaRsiProbBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.trend_prob_bear >= config.trend_prob_bull:
            raise ValueError("trend_prob_bear must be below trend_prob_bull")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._rsi = PineRsi(int(config.rsi_length))
        self._bar_index = -1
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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if state is None or self._has_pending():
            return
        long_sig, short_sig, atr = state
        if long_sig and not is_long:
            self._set_brackets(close, long=True, atr=atr)
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._set_brackets(close, long=False, atr=atr)
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        self._ema_short.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_long.update_raw(close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._rsi.update(close)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._atr.initialized
            and self._rsi.initialized
        ):
            return None

        cfg = self.config
        trend_prob = _sigmoid(float(cfg.k_factor) * (self._ema_short.value - self._ema_long.value))
        rsi_val = float(self._rsi.value)
        direction_prob = _sigmoid(float(cfg.k_factor) * (rsi_val - 50.0))
        long_sig = direction_prob > float(cfg.entry_prob_long) and trend_prob > float(cfg.trend_prob_bull)
        short_sig = direction_prob < float(cfg.entry_prob_short) and trend_prob < float(cfg.trend_prob_bear)
        atr = float(self._atr.value)
        if trade:
            self._bar_index += 1
        if not trade:
            return None
        return long_sig, short_sig, atr

    def _set_brackets(self, close: float, *, long: bool, atr: float) -> None:
        decay = exp(
            -float(self.config.decay_rate)
            * (self._bar_index % int(self.config.decay_cycle))
        )
        stop_dist = atr / decay if decay > 0.0 else atr
        tp_dist = float(self.config.take_profit_atr_mult) * atr / decay if decay > 0.0 else atr
        if long:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + tp_dist
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - tp_dist

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Entry-fixed ATR bracket; missing bracket state is rebuilt from the actual fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0 or not self._atr.initialized:
                return True
            self._set_brackets(entry, long=is_long, atr=float(self._atr.value))
        return self._bracket_hit(long=is_long, high=high, low=low)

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
        self._clear_brackets()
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
        self._bar_index = -1
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
