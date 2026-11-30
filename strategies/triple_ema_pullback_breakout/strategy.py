from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class TripleEmaPullbackBreakoutConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    reward_risk_ratio: PositiveFloat = 2.0
    min_stop_distance: PositiveFloat = 50.0
    risk_per_trade_pct: PositiveFloat = 2.0
    fast_ema_period: PositiveInt = 25
    medium_ema_period: PositiveInt = 100
    slow_ema_period: PositiveInt = 200
    warmup_days: PositiveInt = 2


class _PineEma:
    """EMA state seeded with an SMA to match Pine's bar progression."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class TripleEmaPullbackBreakout(Strategy):
    """Trade fast-EMA pullback breakouts inside a triple-EMA trend."""

    def __init__(self, config: TripleEmaPullbackBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_ema = _PineEma(config.fast_ema_period)
        self.medium_ema = _PineEma(config.medium_ema_period)
        self.slow_ema = _PineEma(config.slow_ema_period)
        self._previous_close: float | None = None
        self._previous_fast_ema: float | None = None
        self._pullback_max_close: float | None = None
        self._pullback_min_close: float | None = None
        self._pending_entry_price: float | None = None
        self._pending_risk_fraction: float | None = None
        self._entry_price: float | None = None
        self._active_risk_fraction: float | None = None
        self._was_position_open = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal, risk_fraction = self._update_signal_state(bar.close.as_double())
        if not self._indicators_ready():
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_open = is_long or is_short
        self._sync_position_state(is_open)

        if is_open:
            if self._exit_triggered(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signal is not None and risk_fraction is not None:
            self._enter(signal, bar.close.as_double(), risk_fraction)

    def _update_signal_state(self, close: float) -> tuple[OrderSide | None, float | None]:
        """Update Pine-compatible state and return side plus entry risk fraction."""
        self.fast_ema.update(close)
        self.medium_ema.update(close)
        self.slow_ema.update(close)

        fast = self.fast_ema.value
        medium = self.medium_ema.value
        slow = self.slow_ema.value
        crossed_above = self._crossed_above(
            previous_close=self._previous_close,
            previous_average=self._previous_fast_ema,
            close=close,
            average=fast,
        )
        crossed_below = self._crossed_below(
            previous_close=self._previous_close,
            previous_average=self._previous_fast_ema,
            close=close,
            average=fast,
        )

        if crossed_above:
            self._pullback_max_close = close
        elif self._pullback_max_close is not None and close > self._pullback_max_close:
            self._pullback_max_close = close

        if crossed_below:
            self._pullback_min_close = close
        elif self._pullback_min_close is not None and close < self._pullback_min_close:
            self._pullback_min_close = close

        signal = self._entry_side(
            crossed_above=crossed_above,
            crossed_below=crossed_below,
            close=close,
            fast_ema=fast,
            medium_ema=medium,
            slow_ema=slow,
            pullback_max_close=self._pullback_max_close,
            pullback_min_close=self._pullback_min_close,
        )
        risk_fraction = None
        if signal == OrderSide.BUY and medium is not None:
            risk_fraction = (close - medium) / close
        elif signal == OrderSide.SELL and medium is not None:
            risk_fraction = (medium - close) / close

        self._previous_close = close
        self._previous_fast_ema = fast
        return signal, risk_fraction

    @staticmethod
    def _crossed_above(
        *,
        previous_close: float | None,
        previous_average: float | None,
        close: float,
        average: float | None,
    ) -> bool:
        """Return whether price crossed from at-or-below to above the EMA."""
        return (
            previous_close is not None
            and previous_average is not None
            and average is not None
            and previous_close <= previous_average
            and close > average
        )

    @staticmethod
    def _crossed_below(
        *,
        previous_close: float | None,
        previous_average: float | None,
        close: float,
        average: float | None,
    ) -> bool:
        """Return whether price crossed from at-or-above to below the EMA."""
        return (
            previous_close is not None
            and previous_average is not None
            and average is not None
            and previous_close >= previous_average
            and close < average
        )

    @staticmethod
    def _entry_side(
        *,
        crossed_above: bool,
        crossed_below: bool,
        close: float,
        fast_ema: float | None,
        medium_ema: float | None,
        slow_ema: float | None,
        pullback_max_close: float | None,
        pullback_min_close: float | None,
    ) -> OrderSide | None:
        """Return the FMZ entry direction after trend and pullback checks."""
        if fast_ema is None or medium_ema is None or slow_ema is None:
            return None
        buy_zone = fast_ema > medium_ema > slow_ema
        sell_zone = fast_ema < medium_ema < slow_ema
        if (
            buy_zone
            and crossed_above
            and pullback_min_close is not None
            and slow_ema < pullback_min_close < fast_ema
        ):
            return OrderSide.BUY
        if (
            sell_zone
            and crossed_below
            and pullback_max_close is not None
            and fast_ema < pullback_max_close < slow_ema
        ):
            return OrderSide.SELL
        return None

    @staticmethod
    def _quantity_for_risk(*, equity: float, risk_pct: float, stop_distance: float) -> float:
        """Return base quantity; zero denotes a rejected non-positive distance."""
        if equity <= 0.0 or risk_pct <= 0.0 or stop_distance <= 0.0:
            return 0.0
        return equity * (risk_pct / 100.0) / stop_distance

    def _account_equity(self) -> float | None:
        """Return quote-currency account equity used by the FMZ sizing formula."""
        assert self.instrument is not None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            self.log.warning(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        return account.balance_total(self.instrument.quote_currency).as_double()

    def _enter(self, side: OrderSide, price: float, risk_fraction: float) -> None:
        assert self.instrument is not None
        medium_distance = price * risk_fraction
        if medium_distance <= self.config.min_stop_distance:
            return
        equity = self._account_equity()
        if equity is None:
            return
        raw_quantity = self._quantity_for_risk(
            equity=equity,
            risk_pct=self.config.risk_per_trade_pct,
            stop_distance=medium_distance,
        )
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning(f"Calculated quantity is invalid for the instrument: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._pending_entry_price = price
        self._pending_risk_fraction = risk_fraction
        self.submit_order(order)

    def _sync_position_state(self, is_open: bool) -> None:
        if is_open and not self._was_position_open:
            self._entry_price = self._pending_entry_price
            self._active_risk_fraction = self._pending_risk_fraction
        elif not is_open:
            self._entry_price = None
            self._active_risk_fraction = None
        self._was_position_open = is_open

    def _exit_triggered(self, *, is_long: bool, high: float, low: float) -> bool:
        """Apply the FMZ fixed stop and reward-multiple target to bar extremes."""
        if self._entry_price is None or self._active_risk_fraction is None:
            return False
        return self._exit_levels_hit(
            is_long=is_long,
            high=high,
            low=low,
            entry_price=self._entry_price,
            risk_fraction=self._active_risk_fraction,
            reward_risk_ratio=self.config.reward_risk_ratio,
        )

    @staticmethod
    def _exit_levels_hit(
        *,
        is_long: bool,
        high: float,
        low: float,
        entry_price: float,
        risk_fraction: float,
        reward_risk_ratio: float,
    ) -> bool:
        """Return whether the bar touched the fixed stop or target."""
        if is_long:
            stop = entry_price * (1.0 - risk_fraction)
            target = entry_price * (1.0 + reward_risk_ratio * risk_fraction)
            return low <= stop or high >= target
        stop = entry_price * (1.0 + risk_fraction)
        target = entry_price * (1.0 - reward_risk_ratio * risk_fraction)
        return high >= stop or low <= target

    def _indicators_ready(self) -> bool:
        return self.fast_ema.initialized and self.medium_ema.initialized and self.slow_ema.initialized

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self._previous_close = None
        self._previous_fast_ema = None
        self._pullback_max_close = None
        self._pullback_min_close = None
        self._pending_entry_price = None
        self._pending_risk_fraction = None
        self._entry_price = None
        self._active_risk_fraction = None
        self._was_position_open = False
