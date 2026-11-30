from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-fisher-reversal-short"


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> tuple[bool, bool]:
        src = (high + low) / 2.0
        raw_up = src - self.multiplier * atr
        raw_down = src + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self.up, self.down, self.trend
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self.trend = 1
        elif prior_trend == 1 and close < prior_up:
            self.trend = -1
        self.prev_close = close
        bear_flip = self.trend == -1 and prior_trend == 1
        bull_flip = self.trend == 1 and prior_trend == -1
        return bull_flip, bear_flip

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class _Fisher:
    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self.fish1 = 0.0
        self.fish2 = 0.0

    def update(self, hl2: float) -> bool:
        self.values.append(hl2)
        if len(self.values) < self.values.maxlen:
            return False
        high, low = max(self.values), min(self.values)
        prior_fish = self.fish1
        normalized = (hl2 - low) / (high - low + 1e-12)
        next_value = 0.66 * (normalized - 0.5) + 0.67 * self.value
        self.value = 0.999 if next_value > 0.99 else -0.999 if next_value < -0.99 else next_value
        self.fish1 = 0.5 * log((1.0 + self.value) / (1.0 - self.value)) + 0.5 * prior_fish
        self.fish2 = prior_fish
        return True

    def reset(self) -> None:
        self.values.clear()
        self.value = self.fish1 = self.fish2 = 0.0


class SupertrendFisherReversalShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fisher_period: PositiveInt = 2
    fisher_threshold: PositiveFloat = 2.5
    atr_period: PositiveInt = 2
    atr_multiplier: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 20


class SupertrendFisherReversalShort(Strategy):
    """Short-only SuperTrend bear flip with Fisher overbought decline.

    FMZ index 4435 (Market-Reversal-Momentum-Strategy.md). Pine short when
    ``fish1 > 2.5`` and ``fish2 > fish1`` (``durum=-1``) plus SuperTrend flips
    from bull to bear. ATR bracket stop above entry and take-profit one ATR below.
    Source ``period: 2m`` (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL``;
    ``fisher_period``/``atr_period`` rescaled 2m→1h (10→2).
    """

    def __init__(self, config: SupertrendFisherReversalShortConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self.atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicSuperTrend(float(config.atr_multiplier))
        self._fisher = _Fisher(int(config.fisher_period))
        self._fisher_armed = False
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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_short or self.portfolio.is_net_long(trade_id)
        stop_hit = in_position and self._stop_leg_hit(close, is_short=is_short)
        tp_hit = in_position and not stop_hit and close <= self._take_profit_price

        signal = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_short = False
        if signal is None or self._has_pending() or (is_short and not tp_hit):
            return

        entry = None
        if signal:
            atr_val = float(self.atr.value)
            mult = float(self.config.atr_multiplier)
            entry = (close, close + mult * atr_val, close - mult * atr_val)
        if tp_hit:
            # Close first; a same-bar entry opens only once actually flat with nothing pending.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def _stop_leg_hit(self, close: float, *, is_short: bool) -> bool:
        """Completed-bar close at/above the entry-time ATR stop; missing state (restart) exits."""
        if not is_short or self._stop_price <= 0.0:
            return True
        return close >= self._stop_price

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        fisher_ready = self._fisher.update((high + low) / 2.0)
        if not self.atr.initialized or not fisher_ready:
            return None

        if self._fisher.fish1 > float(self.config.fisher_threshold) and self._fisher.fish2 > self._fisher.fish1:
            self._fisher_armed = True

        _, bear_flip = self._supertrend.update(high, low, close, float(self.atr.value))
        if not trade:
            return False
        return bear_flip and self._fisher_armed

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float, stop_price: float, take_profit: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )
        self._stop_price = stop_price
        self._take_profit_price = take_profit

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        self._stop_price = self._take_profit_price = 0.0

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
        self.atr.reset()
        self._supertrend.reset()
        self._fisher.reset()
        self._fisher_armed = False
        self._stop_price = self._take_profit_price = 0.0
