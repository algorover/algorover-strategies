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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ut-bot-zlsma-adx-filter"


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


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus_di + minus_di
        dx = abs(plus_di - minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class _AtrTrail:
    def __init__(self, atr_period: int, key: float) -> None:
        self._atr = _WilderRma(atr_period)
        self._key = key
        self.value: float | None = None
        self._prev_src: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, src: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        self._prev_close = close
        if atr_val is None:
            self._prev_src = src
            return
        n_loss = self._key * atr_val
        prior = 0.0 if self.value is None else self.value
        prior_src = src if self._prev_src is None else self._prev_src
        if src > prior and prior_src > prior:
            self.value = max(prior, src - n_loss)
        elif src < prior and prior_src < prior:
            self.value = min(prior, src + n_loss)
        elif src > prior:
            self.value = src - n_loss
        else:
            self.value = src + n_loss
        self._prev_src = src

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._atr.reset()
        self.value = None
        self._prev_src = None
        self._prev_close = None


def _linreg(values: deque[float]) -> float | None:
    n = len(values)
    if n == 0:
        return None
    if n == 1:
        return values[0]
    xs = list(range(n))
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


class _Zlsma:
    def __init__(self, length: int) -> None:
        self._src: deque[float] = deque(maxlen=length)
        self._lsma: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._src.append(src)
        lsma = _linreg(self._src)
        if lsma is None:
            return None
        self._lsma.append(lsma)
        lsma2 = _linreg(self._lsma)
        if lsma2 is None:
            return None
        self.value = lsma + (lsma - lsma2)
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._src.clear()
        self._lsma.clear()
        self.value = None


class UtBotZlsmaAdxFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 2
    atr_key: PositiveFloat = 3.0
    atr_period: PositiveInt = 10
    adx_length: PositiveInt = 20
    adx_min: PositiveFloat = 14.0
    zlsma_length: PositiveInt = 50
    min_profit_pct: PositiveFloat = 0.015
    profit_drawdown_ratio: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 0.004
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class UtBotZlsmaAdxFilter(Strategy):
    """UT Bot ATR trail crossed by fast EMA with ZLSMA and ADX filters.

    FMZ index 3094 (Momentum-Breakout-Trading-Strategy.md). Source ``period: 5m``
    maps to ``5-MINUTE-LAST-EXTERNAL``. Entries fire only from flat
    (``strategy.position_size == 0``). Dynamic profit lock and fixed-percent
    stop mirror Pine ``close_profit_position`` / ``strategy.close`` rules.
    Heikin-Ashi ``src`` defaults to regular close.

    Changelog 2026-08-13: logic review; short profit-peak uses ``entry*(1-profit)``
    (Pine ``update_profit_price`` short branch calls ``get_profit_price(true)``).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); one position, entries only
    when flat with no pending orders. The source ``stop_loss_pct`` (fraction of the
    actual average fill) and the profit lock are evaluated on every completed bar from
    ``avg_px_open`` (restart-safe); an exit cancels open orders and closes reduce-only,
    latched until flat with nothing pending. An open position without a strategy
    position record is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, exits also
    evaluated while indicators warm up.
    """

    def __init__(self, config: UtBotZlsmaAdxFilterConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(config.ema_length)
        self._trail = _AtrTrail(config.atr_period, float(config.atr_key))
        self._zlsma = _Zlsma(int(config.zlsma_length))
        self._dmi = _DmiAdx(int(config.adx_length))
        self._profit_peak = 0.0
        self._profit_scale = float(config.min_profit_pct) / float(config.profit_drawdown_ratio)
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if in_position:
            # Entries fire only from flat; an exit closes and waits for the fill.
            self._manage_exits(bar, is_long)
            return
        if state is None:
            return
        close = bar.close.as_double()
        buy, sell = state
        if buy:
            self._enter(OrderSide.BUY, close)
            self._profit_peak = 0.0
        elif sell:
            self._enter(OrderSide.SELL, close)
            self._profit_peak = 0.0

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = close
        prev_ema = None if not self._ema.initialized else self._ema.value
        prev_trail = self._trail.value
        self._ema.update_raw(src)
        self._trail.update(high, low, close, src)
        self._zlsma.update(src)
        self._dmi.update(high, low, close)
        if (
            not self._ema.initialized
            or not self._trail.initialized
            or not self._zlsma.initialized
            or not self._dmi.initialized
            or prev_trail is None
            or prev_ema is None
        ):
            return None
        ema = self._ema.value
        trail = self._trail.value
        zlsma = self._zlsma.value
        adx_ok = self._dmi.adx > float(self.config.adx_min)
        above = prev_ema <= prev_trail and ema > trail
        below = prev_trail <= prev_ema and trail > ema
        buy = src > trail and above and src > zlsma and adx_ok
        sell = src < trail and below and src < zlsma and adx_ok
        return buy, sell

    def _manage_exits(self, bar: Bar, is_long: bool) -> None:
        close = bar.close.as_double()
        entry = self._avg_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._profit_peak = 0.0
            self._latch_exit(True)
            return
        min_profit = float(self.config.min_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if is_long:
            min_px = entry * (1.0 + min_profit)
            if close >= min_px and (self._profit_peak == 0.0 or close > self._profit_peak):
                self._profit_peak = close
            tp_hit = (
                self._profit_peak > 0.0
                and self._profit_peak * (1.0 - self._profit_scale) >= close
                and min_px <= close
            )
            stop_hit = entry * (1.0 - sl) >= close
        else:
            min_px = entry * (1.0 - min_profit)
            if close <= min_px and (self._profit_peak == 0.0 or close < self._profit_peak):
                self._profit_peak = close
            tp_hit = (
                self._profit_peak > 0.0
                and self._profit_peak * (1.0 + self._profit_scale) <= close
                and min_px >= close
            )
            stop_hit = entry * (1.0 + sl) <= close
        if tp_hit or stop_hit:
            self._profit_peak = 0.0
            self._latch_exit(True)

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._trail.reset()
        self._zlsma.reset()
        self._dmi.reset()
        self._profit_peak = 0.0
        self._exit_pending = False
