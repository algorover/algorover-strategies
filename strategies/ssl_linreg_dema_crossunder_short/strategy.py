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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_linreg(values: list[float], offset: int = 0) -> float:
    length = len(values)
    sum_x = float(length * (length - 1) // 2)
    sum_x2 = float(length * (length - 1) * (2 * length - 1) // 6)
    sum_y = sum(values)
    sum_xy = sum(index * value for index, value in enumerate(values))
    denominator = length * sum_x2 - sum_x * sum_x
    slope = (length * sum_xy - sum_x * sum_y) / denominator if denominator else 0.0
    intercept = (sum_y - slope * sum_x) / length
    return intercept + slope * ((length - 1) + offset)


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


STRATEGY_SLUG = "ssl-linreg-dema-crossunder-short"


class SslLinregDemaCrossunderShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ssl_period: PositiveInt = 89
    dema_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SslLinregDemaCrossunderShort(Strategy):
    """SSL linear-regression channel short with DEMA trend filter.

    FMZ index 5160 (Linear-Regression-and-Dual-Moving-Average-Short-Term-Strategy.md).
    Short on ``crossunder(sslUp, sslDown)`` when ``dema > close``; close on
    ``crossover(sslUp, sslDown)`` or ``crossover(close, dema)``. Pine date filter
    omitted. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    A V3 ``stop_loss_pct`` from the actual average fill is checked on completed bars; a
    hit (or a net position without a strategy position record after a restart) latches
    cancel + reduce-only close until flat with nothing pending.
    """

    def __init__(self, config: SslLinregDemaCrossunderShortConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.ssl_period)
        dema_len = int(config.dema_length)
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._hlv = 0.0
        self._d1 = _PineEma(dema_len)
        self._d1_ema = _PineEma(dema_len)
        self._d2_values: deque[float] = deque(maxlen=dema_len)
        self._dema_sma = SimpleMovingAverage(dema_len)
        self._prev_ssl_up: float | None = None
        self._prev_ssl_down: float | None = None
        self._prev_close: float | None = None
        self._prev_dema: float | None = None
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
        enter_short, close_short = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if close_short and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
        elif enter_short and not in_position:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        period = int(self.config.ssl_period)
        enter_short = close_short = False

        if len(self._highs) >= period:
            sma_high = _pine_linreg(list(self._highs), offset=0)
            sma_low = _pine_linreg(list(self._lows), offset=-1)
            if close > sma_high:
                self._hlv = 1.0
            elif close < sma_low:
                self._hlv = -1.0
            ssl_down = sma_high if self._hlv < 0 else sma_low
            ssl_up = sma_low if self._hlv < 0 else sma_high

            d1 = self._d1.update(close)
            if d1 is not None:
                d1_smooth = self._d1_ema.update(d1)
                if d1_smooth is not None:
                    d2 = 2.0 * d1 - d1_smooth
                    self._d2_values.append(d2)
                    self._dema_sma.update_raw(d2)
            dema = float(self._dema_sma.value) if self._dema_sma.initialized else None

            if trade and dema is not None and self._prev_ssl_up is not None and self._prev_ssl_down is not None:
                prev_up = self._prev_ssl_up
                prev_down = self._prev_ssl_down
                enter_short = (
                    _crossed_under(prev_up, prev_down, ssl_up, ssl_down) and dema > close
                )
                close_short = _crossed_over(prev_up, prev_down, ssl_up, ssl_down) or (
                    self._prev_close is not None
                    and self._prev_dema is not None
                    and _crossed_over(self._prev_close, self._prev_dema, close, dema)
                )
            self._prev_ssl_up = ssl_up
            self._prev_ssl_down = ssl_down
            if dema is not None:
                self._prev_dema = dema
        self._prev_close = close
        return enter_short, close_short

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """V3 percent loss exit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl)
        return high >= entry * (100.0 + sl)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        self._highs.clear()
        self._lows.clear()
        self._hlv = 0.0
        self._d1.reset()
        self._d1_ema.reset()
        self._d2_values.clear()
        self._dema_sma.reset()
        self._prev_ssl_up = None
        self._prev_ssl_down = None
        self._prev_close = None
        self._prev_dema = None
        self._exit_pending = False
