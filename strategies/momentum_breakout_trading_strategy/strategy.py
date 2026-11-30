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


STRATEGY_SLUG = "momentum-breakout-trading-strategy"


class MomentumBreakoutTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    trend_bars: PositiveInt = 1
    body_length: int = 10
    take_percent: float = 0.0
    bands_entry: bool = True
    counter_trend_entry: bool = False
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumBreakoutTradingStrategy(Strategy):
    """Port FMZ 427185 without changing its bar-close signal direction.

    The channel uses the highest and lowest closes. Its width is the simple
    average absolute distance from the rolling channel center, not a standard
    deviation. Trend-following entries occur on pullback candles, while the
    optional counter-trend entries use the opposite signal family.

    Managed runtime contract (Strategy Refactor V3): the legacy ``notional_fraction``
    1.0 of account balance maps to ``order_fraction`` 1.0 of ``initial_capital`` at
    leverage 1 with envelope 1.0, sized by the shared capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the opposite position reduce-only first
    and opens only once flat with nothing pending. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending; no entry on that path. A position without a
    strategy position record (for example after a restart) is closed.
    """

    def __init__(self, config: MomentumBreakoutTradingStrategyConfig) -> None:
        super().__init__(config)
        if not 2 <= int(config.period) <= 200:
            raise ValueError("period must be between 2 and 200")
        if not 1 <= int(config.trend_bars) <= 5:
            raise ValueError("trend_bars must be between 1 and 5")
        if not 0 <= int(config.body_length) <= 50:
            raise ValueError("body_length must be between 0 and 50")
        if not 0.0 <= float(config.take_percent) <= 1000.0:
            raise ValueError("take_percent must be between 0 and 1000")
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
        period = int(config.period)
        trend_bars = int(config.trend_bars)
        self._closes: deque[float] = deque(maxlen=period)
        self._distances: deque[float] = deque(maxlen=period)
        self._above_band: deque[bool] = deque(maxlen=trend_bars)
        self._below_band: deque[bool] = deque(maxlen=trend_bars)
        self._trend: int | None = None
        self._previous_bar_direction = 0
        self._body_ema: float | None = None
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
            self._evaluate_bar(data, position_avg_price=None)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        position_avg_price = self._position_avg_price()
        long_signal, short_signal = self._evaluate_bar(
            bar,
            position_avg_price=position_avg_price,
        )
        if self._risk_exit(bar) or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if long_signal and self.config.allow_long and not is_long:
            self._reverse_to(OrderSide.BUY, close)
        elif short_signal and self.config.allow_short and not is_short:
            self._reverse_to(OrderSide.SELL, close)

    def _evaluate_bar(
        self,
        bar: Bar,
        *,
        position_avg_price: float | None,
    ) -> tuple[bool, bool]:
        """Advance indicator state and return ``(long_signal, short_signal)``."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        body = abs(close - open_price)

        alpha = 2.0 / 31.0
        if self._body_ema is None:
            self._body_ema = body
        else:
            self._body_ema += alpha * (body - self._body_ema)
        scaled_body_ema = self._body_ema / 10.0 * int(self.config.body_length)

        bar_direction = 1 if close > open_price else -1 if close < open_price else 0
        previous_bar_direction = self._previous_bar_direction
        self._previous_bar_direction = bar_direction

        self._closes.append(close)
        period = int(self.config.period)
        if len(self._closes) < period:
            return False, False

        center = (max(self._closes) + min(self._closes)) / 2.0
        self._distances.append(abs(close - center))
        if len(self._distances) < period:
            return False, False

        distance_sma = sum(self._distances) / period
        high_band = center + distance_sma
        low_band = center - distance_sma
        high_band_2 = center + distance_sma * 2.0
        low_band_2 = center - distance_sma * 2.0

        self._above_band.append(close > high_band)
        self._below_band.append(close < low_band)
        trend_bars = int(self.config.trend_bars)
        uptrend = len(self._above_band) == trend_bars and all(self._above_band)
        downtrend = len(self._below_band) == trend_bars and all(self._below_band)
        if downtrend and high < center:
            self._trend = -1
        elif uptrend and low > center:
            self._trend = 1

        bearish_pullback = bar_direction == -1 and (
            previous_bar_direction == -1 or body > scaled_body_ema
        )
        bullish_pullback = bar_direction == 1 and (
            previous_bar_direction == 1 or body > scaled_body_ema
        )
        profitable_long_exit = self._profit_threshold_met(
            close,
            position_avg_price,
            side=1,
        )
        profitable_short_exit = self._profit_threshold_met(
            close,
            position_avg_price,
            side=-1,
        )

        trend_long = self._trend == 1 and bearish_pullback
        trend_short = self._trend == -1 and bullish_pullback
        counter_long = (
            self._trend == -1
            and (bearish_pullback or (self.config.bands_entry and close < low_band_2))
            and profitable_short_exit
        )
        counter_short = (
            self._trend == 1
            and (bullish_pullback or (self.config.bands_entry and close > high_band))
            and profitable_long_exit
        )
        long_signal = trend_long or (self.config.counter_trend_entry and counter_long)
        short_signal = trend_short or (self.config.counter_trend_entry and counter_short)
        return long_signal, short_signal

    def _profit_threshold_met(
        self,
        close: float,
        position_avg_price: float | None,
        *,
        side: int,
    ) -> bool:
        if position_avg_price is None:
            return False
        fraction = float(self.config.take_percent) / 100.0
        if side == 1:
            return close > position_avg_price * (1.0 + fraction)
        return close < position_avg_price * (1.0 - fraction)

    def _position_avg_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self._closes.clear()
        self._distances.clear()
        self._above_band.clear()
        self._below_band.clear()
        self._trend = None
        self._previous_bar_direction = 0
        self._body_ema = None
        self._exit_pending = False
        self._deferred_entry = None
