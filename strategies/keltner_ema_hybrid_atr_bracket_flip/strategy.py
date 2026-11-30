from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "keltner-ema-hybrid-atr-bracket-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        alpha = 2.0 / (self._period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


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


class KeltnerEmaHybridAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    trend_ema_length: PositiveInt = 50
    atr_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KeltnerEmaHybridAtrBracketFlip(Strategy):
    """Keltner reversal plus EMA trend entries with ATR brackets.

    FMZ index 4400 (尺度移动均线与双布林线动量混合交易系统). Pine on ``1h``:
    KC long on crossunder(close, lowerKC), short on crossover(close, upperKC),
    KC exits at mid-band cross; trend long on EMA9/21 cross above EMA50 filter,
    mirrored short; trend exits on opposite EMA9/21 cross. ``strategy.exit`` uses
    stop at 1.5×ATR and limit at 3×ATR refreshed each bar. Netting collapses
    the four Pine entry ids into one position. Managed ``order_fraction`` replaces
    Pine 10% equity sizing.

    Changelog:
    - 2026-08-19: refresh ATR brackets every bar while holding, including bars
      with a same-direction entry signal (Pine ``strategy.exit`` recalculates).
    - 2026-08-19: track KC vs trend entry legs so signal exits only flatten when
      the matching Pine ``strategy.close`` id is active.
    - 2026-09-26: Strategy Refactor V3. Every opening is sized by the shared
      capital-fraction decision against the Runtime exposure snapshot. The
      close-anchored ATR bracket is re-anchored every bar, so a ``stop_loss_pct``
      loss exit from the actual average entry price is added (restart-safe, read
      from the cached position). Bracket/stop breaches cancel open orders and
      close reduce-only through a persistent latch until actually flat with nothing
      pending, with no entry on that path. Flips close first and defer the new entry
      until ``on_position_closed`` proves the account flat with no pending orders.
    """

    def __init__(self, config: KeltnerEmaHybridAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._kc_basis = _PineEma(int(config.kc_length))
        self._atr = _WilderAtr(int(config.kc_length))
        self._ema_fast = _PineEma(int(config.fast_ema_length))
        self._ema_slow = _PineEma(int(config.slow_ema_length))
        self._ema_trend = _PineEma(int(config.trend_ema_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_basis: float | None = None
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._long_kc_active = False
        self._long_trend_active = False
        self._short_kc_active = False
        self._short_trend_active = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, bool, bool] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._stop_hit(high, low, is_long=is_long)
            or self._bracket_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return

        closing = False
        if is_long:
            leg_closed = False
            if self._long_kc_active and signals["exit_long_kc"]:
                self._long_kc_active = False
                leg_closed = True
            if self._long_trend_active and signals["exit_long_trend"]:
                self._long_trend_active = False
                leg_closed = True
            if leg_closed and not self._long_kc_active and not self._long_trend_active:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long, closing = False, True
        if is_short:
            leg_closed = False
            if self._short_kc_active and signals["exit_short_kc"]:
                self._short_kc_active = False
                leg_closed = True
            if self._short_trend_active and signals["exit_short_trend"]:
                self._short_trend_active = False
                leg_closed = True
            if leg_closed and not self._short_kc_active and not self._short_trend_active:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_short, closing = False, True

        atr_val = signals["atr"]
        if atr_val is None:
            return

        if signals["long_kc"] or signals["long_trend"]:
            if is_long:
                # Same-direction signal only re-activates the Pine entry id; no added exposure.
                self._long_kc_active = self._long_kc_active or bool(signals["long_kc"])
                self._long_trend_active = self._long_trend_active or bool(signals["long_trend"])
            else:
                self._stage(OrderSide.BUY, close, atr_val, bool(signals["long_kc"]),
                            bool(signals["long_trend"]), opposite_open=is_short or closing)
                if self._deferred_entry is None:
                    is_long = True
                is_short = False
        elif signals["short_kc"] or signals["short_trend"]:
            if is_short:
                self._short_kc_active = self._short_kc_active or bool(signals["short_kc"])
                self._short_trend_active = self._short_trend_active or bool(signals["short_trend"])
            else:
                self._stage(OrderSide.SELL, close, atr_val, bool(signals["short_kc"]),
                            bool(signals["short_trend"]), opposite_open=is_long or closing)
                if self._deferred_entry is None:
                    is_short = True
                is_long = False

        if is_long or is_short:
            side = OrderSide.BUY if is_long else OrderSide.SELL
            self._set_brackets(close, atr_val, side)

    def _stage(self, side: OrderSide, price: float, atr_val: float, kc_leg: bool,
               trend_leg: bool, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open position first; open only once actually flat.
            self._deferred_entry = (side, price, atr_val, kc_leg, trend_leg)
            self._clear_brackets()
            self._clear_legs()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open_leg(side, price, kc_leg, trend_leg)

    def _open_leg(self, side: OrderSide, price: float, kc_leg: bool, trend_leg: bool) -> None:
        self._enter(side, price)
        if side == OrderSide.BUY:
            self._long_kc_active = kc_leg
            self._long_trend_active = trend_leg
        else:
            self._short_kc_active = kc_leg
            self._short_trend_active = trend_leg

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        self._clear_legs()
        if self._deferred_entry is None:
            return
        side, price, atr_val, kc_leg, trend_leg = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_leg(side, price, kc_leg, trend_leg)
        self._set_brackets(price, atr_val, side)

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
        self._clear_brackets()
        self._clear_legs()
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source ATR bracket re-anchored to the prior bar close (Pine strategy.exit)."""
        if self._stop_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool | float | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        basis = self._kc_basis.update(close)
        atr_val = self._atr.update(high, low, close)
        ema_fast = self._ema_fast.update(close)
        ema_slow = self._ema_slow.update(close)
        ema_trend = self._ema_trend.update(close)

        if (
            basis is None
            or atr_val is None
            or ema_fast is None
            or ema_slow is None
            or ema_trend is None
            or self._prev_close is None
            or self._prev_upper is None
            or self._prev_lower is None
            or self._prev_basis is None
            or self._prev_ema_fast is None
            or self._prev_ema_slow is None
        ):
            self._store_prev(close, basis, atr_val, ema_fast, ema_slow)
            return None

        upper = basis + float(self.config.kc_mult) * atr_val
        lower = basis - float(self.config.kc_mult) * atr_val
        signals = {
            "long_kc": crossed_under(self._prev_close, self._prev_lower, close, lower),
            "short_kc": crossed_over(self._prev_close, self._prev_upper, close, upper),
            "exit_long_kc": crossed_over(self._prev_close, self._prev_basis, close, basis),
            "exit_short_kc": crossed_under(self._prev_close, self._prev_basis, close, basis),
            "long_trend": crossed_over(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow)
            and close > ema_trend,
            "short_trend": crossed_under(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow)
            and close < ema_trend,
            "exit_long_trend": crossed_under(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow),
            "exit_short_trend": crossed_over(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow),
            "atr": atr_val,
        }
        self._store_prev(close, basis, atr_val, ema_fast, ema_slow)
        if not trade:
            return None
        return signals

    def _store_prev(
        self,
        close: float,
        basis: float | None,
        atr_val: float | None,
        ema_fast: float | None,
        ema_slow: float | None,
    ) -> None:
        self._prev_close = close
        if basis is not None and atr_val is not None:
            self._prev_basis = basis
            self._prev_upper = basis + float(self.config.kc_mult) * atr_val
            self._prev_lower = basis - float(self.config.kc_mult) * atr_val
        if ema_fast is not None:
            self._prev_ema_fast = ema_fast
        if ema_slow is not None:
            self._prev_ema_slow = ema_slow

    def _set_brackets(self, close: float, atr_val: float, side: OrderSide) -> None:
        risk = float(self.config.atr_multiplier) * atr_val
        if side == OrderSide.BUY:
            self._stop_price = close - risk
            self._take_profit_price = close + 2.0 * risk
        else:
            self._stop_price = close + risk
            self._take_profit_price = close - 2.0 * risk

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _clear_legs(self) -> None:
        self._long_kc_active = False
        self._long_trend_active = False
        self._short_kc_active = False
        self._short_trend_active = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                )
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
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_basis = None
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._clear_brackets()
        self._clear_legs()
        self._exit_pending = False
        self._deferred_entry = None
