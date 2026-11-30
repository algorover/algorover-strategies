from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from math import sqrt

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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "flexible-mtf-ma-review-long"


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self.length:
            return None
        weights = range(1, self.length + 1)
        self.value = sum(v * w for v, w in zip(self._values, weights)) / sum(weights)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _Rma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 1.0 / length
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return None
        self.value = self.alpha * src + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Hma:
    def __init__(self, length: int) -> None:
        half = max(1, length // 2)
        sqrt_len = max(1, int(round(sqrt(length))))
        self._wma_half = _Wma(half)
        self._wma_full = _Wma(length)
        self._wma_sqrt = _Wma(sqrt_len)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        half = self._wma_half.update(src)
        full = self._wma_full.update(src)
        if half is None or full is None:
            return None
        raw = self._wma_sqrt.update(2.0 * half - full)
        if raw is None:
            return None
        self.value = raw
        return self.value

    def reset(self) -> None:
        self._wma_half.reset()
        self._wma_full.reset()
        self._wma_sqrt.reset()
        self.value = None


class FlexibleMtfMaReviewLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    ma_method: str = "EMA"
    ma_length: PositiveInt = 30
    review_frequency: str = "Weekly"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FlexibleMtfMaReviewLong(Strategy):
    """Long-only close vs multi-timeframe MA review stance.

    FMZ index 4894 (Advanced-Flexible-Multi-Period-Moving-Average-Crossover-Strategy.md).
    Pine ``period: 1d`` with ``request.security(..., ma_timeframe, ...)`` MA (default weekly
    EMA30) and review at Daily/Weekly/Monthly period starts: enter long when period-start
    close >= MA, close when below. Source TF 1d → ``1-DAY-LAST-EXTERNAL``; MA TF W → weekly
    bars.

    Managed runtime contract: one long-only position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot
    (replacing Pine 100% equity sizing). The added ``stop_loss_pct`` loss exit
    (not in the source) is measured from the actual average fill on completed
    daily bars; a hit cancels orders and latches reduce-only closes until
    actually flat.

    Changelog 2026-08-20: period review compares current close vs current MA (Pine assigns
    ``previous_close`` on the same bar before compare, so both are the period-start bar).
    """

    def __init__(self, config: FlexibleMtfMaReviewLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.daily_bar_type = config.bar_type
        self.ma_bar_type = BarType.from_str(f"{config.instrument_id}-{config.ma_bar_spec}")
        self._ma = self._build_ma(config.ma_method, int(config.ma_length))
        self._prev_ma_close: float | None = None
        self._ma_value: float | None = None
        self._period_key: tuple[int, ...] | None = None
        self._first_bar = True

    @staticmethod
    def _build_ma(method: str, length: int):
        if method == "SMA":
            return SimpleMovingAverage(length)
        if method == "EMA":
            return ExponentialMovingAverage(length)
        if method == "WMA":
            return _Wma(length)
        if method == "HMA":
            return _Hma(length)
        if method == "SMMA":
            return _Rma(length)
        raise ValueError(f"Unsupported ma_method: {method}")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.ma_bar_type, start=start)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.ma_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.ma_bar_type:
            self._update_ma_bar(data.close.as_double())
        elif data.bar_type == self.daily_bar_type:
            self._advance_daily(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.ma_bar_type:
            self._update_ma_bar(bar.close.as_double())
            return
        if bar.bar_type != self.daily_bar_type:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._advance_daily(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        signal = self._advance_daily(bar, trade=True)
        if signal is None or self._has_pending():
            return
        close_long, open_long = signal
        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif open_long and not is_long and not is_short:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _period_key_from_ts(self, ts_event: int) -> tuple[int, ...]:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        freq = self.config.review_frequency
        if freq == "Daily":
            return (dt.year, dt.month, dt.day)
        if freq == "Weekly":
            iso = dt.isocalendar()
            return (iso[0], iso[1])
        if freq == "Monthly":
            return (dt.year, dt.month)
        raise ValueError(f"Unsupported review_frequency: {freq}")

    def _update_ma_bar(self, close: float) -> None:
        if self._prev_ma_close is not None:
            if isinstance(self._ma, SimpleMovingAverage):
                self._ma.update_raw(self._prev_ma_close)
            elif isinstance(self._ma, ExponentialMovingAverage):
                self._ma.update_raw(self._prev_ma_close)
            else:
                self._ma.update(self._prev_ma_close)
            if self._ma.initialized:
                if isinstance(self._ma, (SimpleMovingAverage, ExponentialMovingAverage)):
                    self._ma_value = float(self._ma.value)
                else:
                    self._ma_value = float(self._ma.value)
        self._prev_ma_close = close

    def _advance_daily(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        if self._ma_value is None:
            return None

        key = self._period_key_from_ts(bar.ts_event)
        new_period = self._period_key is not None and key != self._period_key
        should_review = self._first_bar or new_period

        close_long = open_long = False
        if should_review and trade:
            if close < self._ma_value:
                close_long = True
            else:
                open_long = True

        if should_review:
            self._period_key = key
            self._first_bar = False

        if not trade:
            return None
        if not should_review:
            return None
        return close_long, open_long

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.ma_bar_type)

    def on_reset(self) -> None:
        if isinstance(self._ma, (SimpleMovingAverage, ExponentialMovingAverage)):
            self._ma.reset()
        else:
            self._ma.reset()
        self._prev_ma_close = None
        self._ma_value = None
        self._period_key = None
        self._first_bar = True
        self._pending_reversal = None
        self._exit_pending = False
