from __future__ import annotations

import math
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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-zone-adx-dca-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def safety_threshold(
    *,
    initial_price: float,
    price_deviation: float,
    step_scale: float,
    current_so: int,
    max_safe_orders: int,
) -> float:
    if step_scale == 1.0:
        return initial_price - initial_price * price_deviation * step_scale * current_so
    capped = min(current_so, max_safe_orders)
    numer = price_deviation * math.pow(step_scale, capped) - price_deviation
    return initial_price - initial_price * (numer / (step_scale - 1.0))


def safety_leg_multiplier(*, safety_order_multiplier: float, volume_scale: float, current_so: int) -> float:
    """Return a safety leg's size relative to the base leg (Pine ``safe_order * scale^(so-1)``)."""
    return safety_order_multiplier * math.pow(volume_scale, current_so - 1)


def cycle_fraction(
    *,
    order_fraction: float,
    safety_order_multiplier: float,
    volume_scale: float,
    max_safety_orders: int,
) -> float:
    """Return the base plus every safety leg as a fraction of ``initial_capital x leverage``."""
    legs = sum(
        safety_leg_multiplier(
            safety_order_multiplier=safety_order_multiplier,
            volume_scale=volume_scale,
            current_so=so,
        )
        for so in range(1, max_safety_orders + 1)
    )
    return order_fraction * (1.0 + legs)


class FibZoneAdxDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fib_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_min: PositiveInt = 25
    di_min: float = 0.0
    di_max: float = 100.0
    require_bullish_di: bool = False
    take_profit_pct: PositiveFloat = 22.0
    safety_order_multiplier: PositiveFloat = 2.0
    price_deviation_pct: PositiveFloat = 6.0
    safety_volume_scale: PositiveFloat = 2.0
    safety_step_scale: PositiveFloat = 1.4
    max_safety_orders: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 55.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.076
    warmup_days: PositiveInt = 60


class FibZoneAdxDcaLong(Strategy):
    """Fibonacci-zone breakout with ADX filter and scaled DCA safety legs.

    FMZ index 5570 (量化交易精准多空策略Fibonacci-Zone-DCA-Strategy.md). Long when
    ``close`` crosses above the downtrend-zone top (``lf``) with ``ADX >= adx_min``,
    optional ``+DI > -DI``, and ``+DI`` in range. Adds safety legs on threshold
    tags; exits all at average-cost take profit. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. USD order sizes mirror Pine ``base_order`` /
    ``safe_order`` notional formulas.
    Review 2026-08-21: safety legs capped at ``max_safety_orders``; trailing TP
    omitted (Pine default ``trailing=0``). Review 2026-08-21: safety-order qty
    sized at ``threshold`` like Pine ``safe_order/ threshold``, fill tracked at close.

    Managed runtime contract: the base leg is ``order_fraction`` of
    ``initial_capital x leverage`` and safety leg ``n`` is that times
    ``safety_order_multiplier x safety_volume_scale^(n-1)`` (replacing the legacy
    fixed USD amounts 100/200). Every leg is one shared capital-fraction decision
    against the Runtime exposure snapshot, so filled legs count as current gross
    exposure; one leg per bar and none while an order is open or in flight. The
    source bounds a cycle at ``max_safety_orders`` legs and the constructor rejects a
    full cycle above ``max_total_exposure_fraction``. The source has no loss exit, so
    a ``stop_loss_pct`` stop from the actual average fill is checked on completed
    bars; it cancels orders and latches reduce-only closes until actually flat. The
    default 55% lies beyond the deepest default safety leg so the ladder is kept.
    """

    def __init__(self, config: FibZoneAdxDcaLongConfig) -> None:
        super().__init__(config)
        if config.di_min > config.di_max:
            raise ValueError("di_min must be <= di_max")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        full_cycle = cycle_fraction(
            order_fraction=config.order_fraction,
            safety_order_multiplier=config.safety_order_multiplier,
            volume_scale=config.safety_volume_scale,
            max_safety_orders=config.max_safety_orders,
        )
        if full_cycle > config.max_total_exposure_fraction:
            raise ValueError("base plus all safety legs exceed max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        length = int(config.fib_length)
        di_len = int(config.di_length)
        adx_len = int(config.adx_smoothing)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._prev_close: float | None = None
        self._prev_lf: float | None = None
        self._plus_dm_seed: deque[float] = deque(maxlen=di_len)
        self._minus_dm_seed: deque[float] = deque(maxlen=di_len)
        self._tr_seed: deque[float] = deque(maxlen=di_len)
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._dx_seed: deque[float] = deque(maxlen=adx_len)
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._cycle_active = False
        self._initial_price = 0.0
        self._current_so = 0
        self._safety_legs = 0
        self._avg_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        state = self._advance(bar, trade=True)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = is_long and self._loss_stop_hit(low=low)
        if self._exit_pending or loss_stop or is_short:
            self._run_exit_latch(is_long or is_short)
            return
        if state is None:
            return

        if self._cycle_active and not is_long:
            self._reset_cycle()
        elif is_long:
            # A position without cycle state (restart) takes profit from its actual fill.
            average = self._avg_price if self._cycle_active else self._average_fill()
            tp_level = average * (1.0 + float(self.config.take_profit_pct) / 100.0)
            if high >= tp_level:
                self._close_cycle()
                return

        if self._has_pending():
            return

        if not self._cycle_active and state["entry"] and close > 0.0 and not is_long:
            self._start_cycle(close)
            return

        if not self._cycle_active or not is_long:
            return

        max_safety = int(self.config.max_safety_orders)
        if self._safety_legs >= max_safety or self._current_so > max_safety:
            return

        threshold = safety_threshold(
            initial_price=self._initial_price,
            price_deviation=float(self.config.price_deviation_pct) / 100.0,
            step_scale=float(self.config.safety_step_scale),
            current_so=self._current_so,
            max_safe_orders=max_safety,
        )
        if low <= threshold:
            multiplier = safety_leg_multiplier(
                safety_order_multiplier=float(self.config.safety_order_multiplier),
                volume_scale=float(self.config.safety_volume_scale),
                current_so=self._current_so,
            )
            old_qty = self._position_qty()
            added = self._buy(threshold, multiplier)
            added_qty = float(added) if added is not None else 0.0
            if added_qty > 0.0:
                total_qty = old_qty + added_qty
                self._avg_price = ((self._avg_price * old_qty) + (close * added_qty)) / total_qty
                self._current_so += 1
                self._safety_legs += 1

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low

        if prev_high is not None and prev_low is not None:
            up = high - prev_high
            down = prev_low - low
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0
            tr = max(
                high - low,
                abs(high - prev_close) if prev_close is not None else high - low,
                abs(low - prev_close) if prev_close is not None else high - low,
            )
            self._update_di(tr, plus_dm, minus_dm)

        self._highs.append(high)
        self._lows.append(low)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        length = int(self.config.fib_length)
        if len(self._highs) < length:
            return None

        hl = max(self._highs)
        ll = min(self._lows)
        dist = hl - ll
        lf = hl - dist * 0.764

        adx, di_plus, di_minus = self._adx_values()
        if adx is None or di_plus is None or di_minus is None:
            self._prev_lf = lf
            return None

        fib_trigger = False
        if trade and self._prev_lf is not None and prev_close is not None:
            fib_trigger = _crossed_over(prev_close, self._prev_lf, close, lf)
        self._prev_lf = lf

        if not trade:
            return None

        di_inrange = di_plus >= float(self.config.di_min) and di_plus <= float(self.config.di_max)
        adx_ok = adx >= float(self.config.adx_min)
        di_ok = (not self.config.require_bullish_di) or (di_plus > di_minus)
        entry = fib_trigger and adx_ok and di_inrange and di_ok
        return {"entry": entry, "lf": lf, "adx": adx}

    def _update_di(self, tr: float, plus_dm: float, minus_dm: float) -> None:
        di_len = int(self.config.di_length)
        adx_len = int(self.config.adx_smoothing)

        if self._tr_rma is None:
            self._tr_seed.append(tr)
            self._plus_dm_seed.append(plus_dm)
            self._minus_dm_seed.append(minus_dm)
            if len(self._tr_seed) < di_len:
                return
            self._tr_rma = sum(self._tr_seed) / di_len
            self._plus_rma = sum(self._plus_dm_seed) / di_len
            self._minus_rma = sum(self._minus_dm_seed) / di_len
        else:
            weight = float(di_len)
            self._tr_rma = ((weight - 1.0) * self._tr_rma + tr) / weight
            self._plus_rma = ((weight - 1.0) * self._plus_rma + plus_dm) / weight
            self._minus_rma = ((weight - 1.0) * self._minus_rma + minus_dm) / weight

        if self._tr_rma == 0.0:
            return
        di_plus = 100.0 * self._plus_rma / self._tr_rma
        di_minus = 100.0 * self._minus_rma / self._tr_rma
        denom = di_plus + di_minus
        dx = 0.0 if denom == 0.0 else 100.0 * abs(di_plus - di_minus) / denom

        if self._adx_rma is None:
            self._dx_seed.append(dx)
            if len(self._dx_seed) < adx_len:
                return
            self._adx_rma = sum(self._dx_seed) / adx_len
        else:
            weight = float(adx_len)
            self._adx_rma = ((weight - 1.0) * self._adx_rma + dx) / weight

    def _adx_values(self) -> tuple[float | None, float | None, float | None]:
        if self._tr_rma is None or self._tr_rma == 0.0 or self._adx_rma is None:
            return None, None, None
        di_plus = 100.0 * self._plus_rma / self._tr_rma
        di_minus = 100.0 * self._minus_rma / self._tr_rma
        return self._adx_rma, di_plus, di_minus

    def _start_cycle(self, close: float) -> None:
        if self._buy(close) is None:
            return
        self._cycle_active = True
        self._initial_price = close
        self._current_so = 1
        self._safety_legs = 0
        self._avg_price = close

    def _close_cycle(self) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_cycle()

    def _reset_cycle(self) -> None:
        self._cycle_active = False
        self._initial_price = 0.0
        self._current_so = 0
        self._safety_legs = 0
        self._avg_price = 0.0

    def _buy(self, price: float, multiplier: float = 1.0) -> Quantity | None:
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return None
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return quantity

    def _qty(self, price: float, multiplier: float = 1.0) -> Quantity | None:
        """Size one leg from the Runtime snapshot; never assume flat or read balance.

        ``multiplier`` is the bounded safety-leg size relative to the base leg.
        """
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            contract = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=contract,
                strategy_size_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=contract,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _position_qty(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return positions[0].quantity.as_double()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, low: float) -> bool:
        """Percent stop below the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        return low * 100.0 <= average * (100.0 - float(self.config.stop_loss_pct))

    def _run_exit_latch(self, has_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._reset_cycle()
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_lf = None
        self._plus_dm_seed.clear()
        self._minus_dm_seed.clear()
        self._tr_seed.clear()
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._dx_seed.clear()
        self._adx_rma = None
        self._prev_high = None
        self._prev_low = None
        self._exit_pending = False
        self._reset_cycle()
