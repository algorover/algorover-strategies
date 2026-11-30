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


_DAY_NS = 86_400_000_000_000


class _SignalState:
    """Track Pine-style EMA/SMA crosses and the source momentum sign."""

    def __init__(self, ema_period: int, sma_period: int, sentiment_length: int) -> None:
        self.ema_period = ema_period
        self.sma_period = sma_period
        self.sentiment_length = sentiment_length
        self.closes: deque[float] = deque(maxlen=max(sma_period, sentiment_length + 1))
        self.ema_seed: list[float] = []
        self.ema: float | None = None
        self.previous_ema: float | None = None
        self.previous_sma: float | None = None

    def update(self, close: float) -> tuple[int, int]:
        """Return the moving-average cross and momentum directions."""
        self.closes.append(close)
        if self.ema is None:
            self.ema_seed.append(close)
            if len(self.ema_seed) == self.ema_period:
                self.ema = sum(self.ema_seed) / self.ema_period
        else:
            alpha = 2.0 / (self.ema_period + 1.0)
            self.ema = alpha * close + (1.0 - alpha) * self.ema

        sma = None
        if len(self.closes) >= self.sma_period:
            recent = list(self.closes)[-self.sma_period :]
            sma = sum(recent) / self.sma_period

        cross = 0
        if (
            self.ema is not None
            and sma is not None
            and self.previous_ema is not None
            and self.previous_sma is not None
        ):
            if self.ema > sma and self.previous_ema <= self.previous_sma:
                cross = 1
            elif self.ema < sma and self.previous_ema >= self.previous_sma:
                cross = -1

        if self.ema is not None and sma is not None:
            self.previous_ema = self.ema
            self.previous_sma = sma

        momentum = 0
        if len(self.closes) > self.sentiment_length:
            reference = self.closes[-self.sentiment_length - 1]
            momentum = 1 if close > reference else -1
        return cross, momentum

    @property
    def initialized(self) -> bool:
        return self.ema is not None and len(self.closes) > self.sentiment_length

    def reset(self) -> None:
        self.closes.clear()
        self.ema_seed.clear()
        self.ema = None
        self.previous_ema = None
        self.previous_sma = None


class _DailySuperTrend:
    """Aggregate hourly bars and expose Pine SuperTrend's daily direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.current_bucket: int | None = None
        self.high: float | None = None
        self.low: float | None = None
        self.close: float | None = None
        self.previous_daily_close: float | None = None
        self.true_ranges: list[float] = []
        self.atr: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.line: float | None = None
        self.direction: int | None = None

    def update_hour(self, ts_event: int, high: float, low: float, close: float) -> None:
        """Update one hourly bar whose event timestamp denotes its close."""
        bucket = max(ts_event - 1, 0) // _DAY_NS
        if self.current_bucket is not None and bucket != self.current_bucket:
            self._finish_day()
        if self.current_bucket is None:
            self.current_bucket = bucket
            self.high = high
            self.low = low
        else:
            self.high = max(self.high if self.high is not None else high, high)
            self.low = min(self.low if self.low is not None else low, low)
        self.close = close
        if ts_event > 0 and ts_event % _DAY_NS == 0:
            self._finish_day()

    def _finish_day(self) -> None:
        if self.high is None or self.low is None or self.close is None:
            self.current_bucket = None
            return
        if self.previous_daily_close is None:
            true_range = self.high - self.low
        else:
            true_range = max(
                self.high - self.low,
                abs(self.high - self.previous_daily_close),
                abs(self.low - self.previous_daily_close),
            )
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) == self.atr_period:
                self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (
                self.atr * (self.atr_period - 1) + true_range
            ) / self.atr_period
        if self.atr is not None:
            self._update_bands(self.high, self.low, self.close, self.atr)
        self.previous_daily_close = self.close
        self.current_bucket = None
        self.high = None
        self.low = None
        self.close = None

    def _update_bands(self, high: float, low: float, close: float, atr: float) -> None:
        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self.factor * atr
        raw_lower = midpoint - self.factor * atr
        if self.upper_band is None or self.lower_band is None or self.line is None:
            upper = raw_upper
            lower = raw_lower
            line = upper
        else:
            previous_upper = self.upper_band
            previous_lower = self.lower_band
            previous_close = self.previous_daily_close
            upper = (
                raw_upper
                if raw_upper < previous_upper
                or (previous_close is not None and previous_close > previous_upper)
                else previous_upper
            )
            lower = (
                raw_lower
                if raw_lower > previous_lower
                or (previous_close is not None and previous_close < previous_lower)
                else previous_lower
            )
            if self.line == previous_upper:
                line = lower if close > upper else upper
            else:
                line = upper if close < lower else lower
        self.upper_band = upper
        self.lower_band = lower
        self.line = line
        self.direction = -1 if line == lower else 1

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


STRATEGY_SLUG = "moving-average-colored-ema-sma"


class MovingAverageColoredEmaSmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 13
    sma_period: PositiveInt = 23
    sentiment_length: PositiveInt = 50
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MovingAverageColoredEmaSma(Strategy):
    """Reverse on aligned hourly MA crosses, momentum, and daily SuperTrend.

    Managed runtime contract (Strategy Refactor V3): openings are sized by the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MovingAverageColoredEmaSmaConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            config.ema_period,
            config.sma_period,
            config.sentiment_length,
        )
        self._supertrend = _DailySuperTrend(config.atr_period, config.supertrend_factor)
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        if self._risk_exit(bar):
            return
        if direction is None or self._has_pending():
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._reverse_to(side, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update the signals and return the aligned ``LONG``/``SHORT`` entry, if any."""
        cross, momentum = self._update(bar)
        if not self._signals.initialized or self._supertrend.direction is None:
            return None
        direction = self._supertrend.direction
        # Opposite aligned signals reverse the net position as Pine entries do.
        if cross == 1 and momentum == 1 and direction < 0:
            return "LONG"
        if cross == -1 and momentum == -1 and direction > 0:
            return "SHORT"
        return None

    def _update(self, bar: Bar) -> tuple[int, int]:
        close = bar.close.as_double()
        self._supertrend.update_hour(
            bar.ts_event,
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        return self._signals.update(close)

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._supertrend.reset()
        self._exit_pending = False
        self._deferred_entry = None
