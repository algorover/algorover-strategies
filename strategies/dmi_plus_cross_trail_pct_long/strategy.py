from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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

    def update(self, value: float) -> float | None:
        if not self._ready:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _DmiAdx:
    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._tr = _WilderRma(di_length)
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_plus_di: float | None = None
        self._prev_minus_di: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return False, False

        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        tr_r = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if tr_r is None or plus_r is None or minus_r is None or tr_r == 0.0:
            return False, False

        prev_plus = self.plus_di
        prev_minus = self.minus_di
        self.plus_di = 100.0 * plus_r / tr_r
        self.minus_di = 100.0 * minus_r / tr_r
        denom = self.plus_di + self.minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(self.plus_di - self.minus_di) / denom
        adx = self._adx.update(dx)
        long_cross = (
            self._prev_plus_di is not None
            and self._prev_minus_di is not None
            and prev_plus <= prev_minus
            and self.plus_di > self.minus_di
        )
        self._prev_plus_di = self.plus_di
        self._prev_minus_di = self.minus_di
        if adx is not None:
            self.adx = adx
            self.initialized = True
        return long_cross, False

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_plus_di = None
        self._prev_minus_di = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self.adx = 0.0
        self.initialized = False


STRATEGY_SLUG = "dmi-plus-cross-trail-pct-long"


class DmiPlusCrossTrailPctLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 6
    adx_smoothing: PositiveInt = 14
    trail_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DmiPlusCrossTrailPctLong(Strategy):
    """+DI crossover long with prior-bar-high percent trailing stop.

    FMZ index 5085 (Moving-Average-Trend-Tracking-Strategy.md). Executable Pine:
    ``ta.crossover(plus, minus)`` opens long; ``strategy.exit`` trails stop at
    ``high[1] * (1 - trail_pct)`` ratcheted upward. ADX min/max plot bands are
    unused in entry logic. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-20: entry trail init uses prior-bar high, not current bar.
    V3: one long position sized by managed capital fraction; a triggered trail
    latches a reduce-only exit until the account is flat with no pending orders.
    """

    def __init__(self, config: DmiPlusCrossTrailPctLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.trail_loss_pct < 100.0:
            raise ValueError("trail_loss_pct must be between 0 and 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _DmiAdx(int(config.di_length), int(config.adx_smoothing))
        self._prev_high: float | None = None
        self._trail_stop = 0.0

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

        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        # A long without a known stop (e.g. restart) ratchets from zero, i.e.
        # initializes the trail from the prior-bar high instead of running unprotected.
        if is_long and not self._exit_pending and self._prev_high is not None:
            trail_pct = float(self.config.trail_loss_pct) / 100.0
            candidate = self._prev_high * (1.0 - trail_pct)
            self._trail_stop = max(candidate, self._trail_stop)
            if low <= self._trail_stop:
                self._exit_pending = True

        prior_high = self._prev_high
        long_cross, _ = self._advance(bar, trade=True)
        if self._exit_pending and self._continue_exit():
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if long_cross and not is_long:
            if self._enter(OrderSide.BUY, close) and prior_high is not None:
                trail_pct = float(self.config.trail_loss_pct) / 100.0
                self._trail_stop = prior_high * (1.0 - trail_pct)

    def _continue_exit(self) -> bool:
        """Keep a triggered trail exit latched until actually flat with no pending orders.

        Returns True while the exit is still in progress (no new entry this bar).
        """
        self.cancel_all_orders(self.config.instrument_id)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._trail_stop = 0.0
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_cross, _ = self._dmi.update(high, low, close)
        self._prev_high = high
        return (long_cross if trade and self._dmi.initialized else False), False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Size the only opening path from the Runtime exposure snapshot.

        Never reads account balance for sizing and never assumes a flat account
        or zero reserved opening orders.
        """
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
        self._exit_pending = False
        self._dmi.reset()
        self._prev_high = None
        self._trail_stop = 0.0
