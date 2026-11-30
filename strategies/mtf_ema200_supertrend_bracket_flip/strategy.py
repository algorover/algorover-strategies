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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-ema200-supertrend-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _PineSupertrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int]:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None, 0
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        self.direction = direction
        return self.supertrend, direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


class MtfEma200SupertrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_length: PositiveInt = 200
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    risk_reward: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEma200SupertrendBracketFlip(Strategy):
    """1h EMA200 bias with 15m Supertrend edge entries and 2R brackets.

    FMZ index 4091 (Multi-Timeframe-Trend-Following-with-Supertrend-Momentum-Optimization-Strategy.md).
    Pine ``period: 1h`` chart with 15m Supertrend entries: long when 1h close > EMA200 and
    Supertrend flips up; short when below EMA200 and Supertrend flips down. Stop at Supertrend
    level, take-profit at 2x risk distance. Closes prior position before a new edge signal.
    2026-08-18: edge detect on combined buySignal/sellSignal, not Supertrend direction alone.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). An opposite edge closes the
    open position reduce-only first and opens only in ``on_position_closed`` once flat
    with no pending orders. The Supertrend stop / 2R take-profit is armed when the entry
    is submitted; an entry whose Supertrend level is not on the protective side is
    skipped. A bracket hit cancels open orders and closes reduce-only, latching until
    flat with nothing pending. The Supertrend level cannot be rebuilt after a restart,
    so a position without an in-memory stop or strategy record is closed via the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    protected entries and exit latch.
    """

    def __init__(self, config: MtfEma200SupertrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._st = _PineSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._ema200 = ExponentialMovingAverage(int(config.ema_length))
        self._htf_close = 0.0
        self._htf_above = False
        self._htf_below = False
        self._prev_buy_signal = False
        self._prev_sell_signal = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_sig, short_sig = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._risk_exit(high, low, is_long=is_long)
        if self._exit_pending or risk_exit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if long_sig:
            side = OrderSide.BUY
        elif short_sig:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # The source closes the prior position on every new edge signal. An opposite
            # edge opens the new side only after the close, once actually flat.
            same_side = is_long if side == OrderSide.BUY else is_short
            self._clear_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not same_side:
                self._deferred_entry = (side, close)
            return
        self._enter(side, close)

    def _advance_htf(self, close: float) -> None:
        self._htf_close = close
        self._ema200.update_raw(close)
        if self._ema200.initialized:
            ema = float(self._ema200.value)
            self._htf_above = close > ema
            self._htf_below = close < ema

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        st_val, direction = self._st.update(high, low, close)
        if not trade or st_val is None or not self._ema200.initialized:
            return False, False

        is_up = direction < 0
        is_down = direction > 0
        buy_signal = self._htf_above and is_up
        sell_signal = self._htf_below and is_down
        buy = buy_signal and not self._prev_buy_signal
        sell = sell_signal and not self._prev_sell_signal
        self._prev_buy_signal = buy_signal
        self._prev_sell_signal = sell_signal
        return buy, sell

    def _bracket_levels(self, side: OrderSide, close: float) -> tuple[float, float] | None:
        st = self._st.supertrend
        if st is None:
            return None
        stop = float(st)
        if side == OrderSide.BUY:
            risk = close - stop
            if risk <= 0.0:
                return None
            return stop, close + float(self.config.risk_reward) * risk
        risk = stop - close
        if risk <= 0.0:
            return None
        return stop, close - float(self.config.risk_reward) * risk

    def _risk_exit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._strategy_entry() is None or self._stop_price <= 0.0:
            # No strategy record, or no Supertrend stop in memory (e.g. after a restart):
            # the signal-bar Supertrend level cannot be rebuilt, so exit rather than hold.
            return True
        return self._bracket_hit(high=high, low=low, is_long=is_long)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            if low <= self._stop_price:
                return True
            return self._take_profit_price > 0.0 and high >= self._take_profit_price
        if high >= self._stop_price:
            return True
        return self._take_profit_price > 0.0 and low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        levels = self._bracket_levels(side, price)
        if levels is None:
            # No valid Supertrend stop on the protective side: do not open unprotected.
            return
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._stop_price, self._take_profit_price = levels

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._st.reset()
        self._ema200.reset()
        self._htf_close = 0.0
        self._htf_above = False
        self._htf_below = False
        self._prev_buy_signal = False
        self._prev_sell_signal = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
