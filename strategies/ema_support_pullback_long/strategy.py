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

STRATEGY_SLUG = "ema-support-pullback-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class WilderAtr:
    """Pine ``ta.atr`` with Wilder smoothing and SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._seed.clear()


class EmaSupportPullbackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_trend_length: PositiveInt = 200
    support_lookback: PositiveInt = 20
    atr_length: PositiveInt = 28
    atr_multiplier_sl: PositiveFloat = 1.0
    atr_multiplier_tp1: PositiveFloat = 5.0
    atr_multiplier_tp2: PositiveFloat = 10.0
    support_atr_band: PositiveFloat = 0.5
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSupportPullbackLong(Strategy):
    """Trend EMA uptrend pullback to rolling support with staged ATR exits.

    FMZ index 3422 (Support-Level-and-Trend-EMA-Based-Long-Strategy.md).
    Executable Pine: long when ``close > emaTrend`` and ``close <= support + 0.5*atr``;
    stop at ``support - atr*sl_mult``; partial TP at 5x ATR and full TP at 10x ATR.
    Source ``period: 2d`` (Binance unsupported) → ``1-DAY-LAST-EXTERNAL`` with
    lookback lengths doubled (100→200, 10→20, 14→28). Managed ``order_fraction``
    replaces Pine ``strategy.equity`` risk-percent sizing.
    Review 2026-08-14: Wilder ATR uses SMA seed per Pine ``ta.atr``.

    Managed runtime contract: the single long entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot and only while
    flat. The support/ATR stop and the full take-profit latch (cancel open orders,
    keep closing reduce-only) until actually flat with nothing pending; no entry is
    taken on that path. The partial take-profit closes half of the actual position
    reduce-only. A position without recorded stop state (e.g. after a restart; the
    entry-time support and ATR cannot be recovered) is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart fail-closed exit.
    """

    def __init__(self, config: EmaSupportPullbackLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier_sl < 0.1:
            raise ValueError("atr_multiplier_sl must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.support_lookback)
        self._lows: deque[float] = deque(maxlen=lb)
        self._ema_trend: float | None = None
        self._atr = WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit1 = 0.0
        self._take_profit2 = 0.0
        self._partial_taken = False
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
            self._advance(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig = self._advance(bar, allow_orders=True)

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short or a long without recorded stop state
        # (e.g. after a restart) cannot be protected and is closed.
        unprotected = in_position and (is_short or self._stop_price <= 0.0)
        stop_hit = is_long and not unprotected and low <= self._stop_price
        if self._exit_pending or unprotected or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return

        if is_long:
            if not self._partial_taken and self._take_profit1 > 0 and high >= self._take_profit1:
                self._close_fraction(0.5)
                self._partial_taken = True
            elif self._take_profit2 > 0 and high >= self._take_profit2:
                self._clear_brackets()
                self._latch_exit(True)
                return

        if long_sig and not is_long:
            self._open(close)

    def _open(self, close: float) -> None:
        """Enter long; fix the stop and targets from the signal bar only on submit."""
        if not self._enter(OrderSide.BUY, close):
            return
        support = min(self._lows) if self._lows else close
        atr = self._atr.value if self._atr.value is not None else close * 0.02
        self._stop_price = support - atr * float(self.config.atr_multiplier_sl)
        self._take_profit1 = close + atr * float(self.config.atr_multiplier_tp1)
        self._take_profit2 = close + atr * float(self.config.atr_multiplier_tp2)
        self._partial_taken = False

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

    def _advance(self, bar: Bar, *, allow_orders: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._ema_trend = ema_next(self._ema_trend, close, int(self.config.ema_trend_length))
        self._atr.update(high, low, close)
        self._lows.append(low)

        long_sig = False
        if allow_orders and self._ema_trend is not None and self._atr.value is not None and self._lows:
            support = min(self._lows)
            band = self._atr.value * float(self.config.support_atr_band)
            is_trending_up = close > self._ema_trend
            near_support = close <= support + band
            long_sig = is_trending_up and near_support

        self._prev_close = close
        return long_sig

    def _close_fraction(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        qty = float(pos.quantity) * fraction
        if qty <= 0:
            return
        try:
            quantity = self.instrument.make_qty(qty, round_down=True) if self.instrument else None
        except ValueError:
            return
        if quantity is None or quantity.as_double() <= 0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit1 = 0.0
        self._take_profit2 = 0.0
        self._partial_taken = False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._lows.clear()
        self._ema_trend = None
        self._atr.reset()
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
