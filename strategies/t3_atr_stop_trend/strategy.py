from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _TillsonT3:
    def __init__(self, length: int, b: float = 0.7) -> None:
        self._emas = [ExponentialMovingAverage(length) for _ in range(6)]
        b3 = b * b * b
        self._c1 = -b3
        self._c2 = 3.0 * b * b + 3.0 * b3
        self._c3 = -6.0 * b * b - 3.0 * b - 3.0 * b3
        self._c4 = 1.0 + 3.0 * b + b3 + 3.0 * b * b

    def update(self, price: float) -> float | None:
        stage = price
        for ema in self._emas:
            ema.update_raw(stage)
            if not ema.initialized:
                return None
            stage = ema.value
        values = [ema.value for ema in self._emas]
        return self._c1 * values[5] + self._c2 * values[4] + self._c3 * values[3] + self._c4 * values[2]

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


STRATEGY_SLUG = "t3-atr-stop-trend"


class T3AtrStopTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    t3_length: PositiveInt = 100
    atr_key: PositiveFloat = 1.0
    atr_period: PositiveInt = 50
    risk_reward_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class T3AtrStopTrend(Strategy):
    """UT Bot ATR trailing-stop crosses with T3-scaled bracket exits.

    Pine entries fire on ``buy`` / ``sell`` (``src`` crossing the UT trailing
    stop while above/below it). Bracket ``stop`` / ``limit`` levels are set only
    when the complementary T3 side filter ``buySignal3`` / ``sellSignal3`` is
    also true at entry. Heikin-Ashi ``src`` defaults to regular ``close`` here
    because the framework has no HA series. Managed ``order_fraction`` sizing
    replaces fixed contract alerts; bracket checks run on bar high/low each bar.

    2026-08-12: Cascade T3 EMA stages; keep brackets when UT entry fires without T3 filter.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal (or a bracket exit followed by an
    opposite signal) closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. Because
    the bracket is only set when the T3 filter agrees, the added ``stop_loss_pct`` loss
    exit (not in the source) is always active from the actual average entry price and
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: T3AtrStopTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._t3 = _TillsonT3(int(config.t3_length), 0.7)
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._trail: float | None = None
        self._prev_src: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy, sell, buy_filter, sell_filter, n_loss = signals
        close = bar.close.as_double()

        closing = False
        if in_position:
            if is_long:
                bracket_stop = self._stop_price > 0.0 and low <= self._stop_price
                bracket_tp = self._take_profit_price > 0.0 and high >= self._take_profit_price
            else:
                bracket_stop = self._stop_price > 0.0 and high >= self._stop_price
                bracket_tp = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if bracket_stop or bracket_tp:
                self.close_all_positions(trade_id, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0
                closing = True

        rr = float(self.config.risk_reward_ratio)
        if buy:
            if buy_filter:
                self._stop_price = close - n_loss
                self._take_profit_price = close + n_loss * rr
            side = None if is_long else OrderSide.BUY
        elif sell:
            if sell_filter:
                self._stop_price = close + n_loss
                self._take_profit_price = close - n_loss * rr
            side = None if is_short else OrderSide.SELL
        else:
            return
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool = False,
    ) -> tuple[bool, bool, bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        src = close
        self.atr.update_raw(high, low, close)
        t3 = self._t3.update(close)
        if not self.atr.initialized or t3 is None:
            self._prev_src = src
            return None

        n_loss = float(self.config.atr_key) * self.atr.value
        prior_trail = 0.0 if self._trail is None else self._trail
        prior_src = src if self._prev_src is None else self._prev_src

        if src > prior_trail:
            candidate = src - n_loss
        else:
            candidate = src + n_loss
        if src < prior_trail and prior_src < prior_trail:
            trail = min(prior_trail, src + n_loss)
        elif src > prior_trail and prior_src > prior_trail:
            trail = max(prior_trail, src - n_loss)
        else:
            trail = candidate
        self._trail = trail

        above = prior_src <= prior_trail and src > trail
        below = prior_src >= prior_trail and src < trail
        buy = src > trail and above
        sell = src < trail and below
        buy_filter = close < t3
        sell_filter = close > t3
        self._prev_src = src
        return buy, sell, buy_filter, sell_filter, n_loss

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._t3.reset()
        self.atr.reset()
        self._trail = self._prev_src = None
        self._stop_price = self._take_profit_price = 0.0
