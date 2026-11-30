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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-breakthrough-silver-line"


class MomentumBreakthroughSilverLineConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    oscillator_sma: bool = False
    signal_sma: bool = False
    option1: bool = True
    option2: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def _signal_conditions(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    average: float,
    histogram: float,
    previous_histogram: float,
    previous_highs: tuple[float, float, float],
    previous_lows: tuple[float, float, float],
    option1: bool,
    option2: bool,
) -> tuple[bool, bool]:
    """Return the source-compatible long and short entry decisions.

    Pine's numeric direction arguments are intentionally preserved: bearish
    source signals enter long, while bullish source signals enter short.
    """
    high_1, high_2, high_3 = previous_highs
    low_1, low_2, low_3 = previous_lows
    bullish = close > open_price and close > average and histogram > 0 and histogram > previous_histogram
    bearish = close < open_price and close < average and histogram < 0 and histogram < previous_histogram
    strict_bullish = (
        bullish
        and high > high_1 > high_2
        and close > high_1
        and close > high_2
        and close > high_3
    )
    strict_bearish = (
        bearish
        and low < low_1 < low_2
        and close < low_1
        and close < low_2
        and close < low_3
    )
    enter_long = (option1 and strict_bearish) or (option2 and bearish)
    enter_short = (option1 and strict_bullish) or (option2 and bullish)
    return enter_long, enter_short


class MomentumBreakthroughSilverLine(Strategy):
    """One-hour MACD momentum reversal with a one-bar position lifetime.

    This ports FMZ strategy 440727. Signals are evaluated on completed bars,
    entries retain the source's inverted numeric direction, and any open
    position is closed on the next completed bar; the source has no stop or target.

    Strategy Refactor V3: the source account-balance sizing is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (legacy ``notional_fraction`` 1.0 maps to ``order_fraction`` 1.0 at venue
    leverage 1 with envelope 1.0, so new entries are rejected while current
    equity is below initial capital). An added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. A net position without
    a strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch; ``notional_fraction`` removed.
    """

    def __init__(self, config: MomentumBreakthroughSilverLineConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        average_type = SimpleMovingAverage if config.oscillator_sma else ExponentialMovingAverage
        signal_type = SimpleMovingAverage if config.signal_sma else ExponentialMovingAverage
        self._price_average = SimpleMovingAverage(int(config.ma_length))
        self._macd_fast = average_type(int(config.macd_fast))
        self._macd_slow = average_type(int(config.macd_slow))
        self._macd_signal = signal_type(int(config.macd_signal))
        self._previous_histogram: float | None = None
        self._previous_highs: deque[float] = deque(maxlen=3)
        self._previous_lows: deque[float] = deque(maxlen=3)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        self._trade(bar, signals)

    def _trade(self, bar: Bar, signals: tuple[bool, bool] | None) -> None:
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending():
            return

        if in_position:
            # Source one-bar lifetime: any open position closes on the next completed bar.
            self.close_all_positions(instrument_id, reduce_only=True)
            return

        enter_long, enter_short = signals
        close = bar.close.as_double()
        if enter_long:
            self._enter(OrderSide.BUY, close)
        elif enter_short:
            self._enter(OrderSide.SELL, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._price_average.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        result: tuple[bool, bool] | None = None
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
            if self._macd_signal.initialized:
                histogram = macd_line - float(self._macd_signal.value)
                if (
                    trade
                    and self._price_average.initialized
                    and self._previous_histogram is not None
                    and len(self._previous_highs) == 3
                    and len(self._previous_lows) == 3
                ):
                    result = _signal_conditions(
                        open_price=open_price,
                        high=high,
                        low=low,
                        close=close,
                        average=float(self._price_average.value),
                        histogram=histogram,
                        previous_histogram=self._previous_histogram,
                        previous_highs=tuple(self._previous_highs),
                        previous_lows=tuple(self._previous_lows),
                        option1=self.config.option1,
                        option2=self.config.option2,
                    )
                self._previous_histogram = histogram

        self._previous_highs.appendleft(high)
        self._previous_lows.appendleft(low)
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
