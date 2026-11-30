from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-icm-impulse-rr-bracket-flip"


class EmaIcmImpulseRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 10
    impulsive_body_min_pct: PositiveFloat = 0.00015
    risk_reward_multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaIcmImpulseRrBracketFlip(Strategy):
    """EMA cross impulse-correction-impulse entries with risk-reward brackets.

    FMZ index 4642 (指数移动平均线交叉脉冲趋势分析交易策略-Exponential-Moving-Average-
    Cross-Impulsive-Trend-Analysis-Trading-Strategy.md). After ``crossover(close, ema)``,
    bars 1-3 must form bullish impulse, bearish correction, bullish impulse breaking
    prior highs (mirror for shorts). Stop at signal-bar extreme; take-profit at
    ``risk_reward_multiplier`` times risk. Pine tick body minimum mapped to
    ``impulsive_body_min_pct`` (10 ticks × mintick ≈ 0.00015% at BTC ~65k). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Review 2026-08-19: tick→pct scale fix.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry (with its brackets) until ``on_position_closed`` proves
    the account flat with no pending orders. Brackets are recorded only when an entry is
    submitted; stop and take profit are checked independently on completed bars. Without
    a recorded stop (for example after a restart) the stop falls back to ``stop_loss_pct``
    from the actual average entry price. A stop hit cancels open orders and latches
    reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop fallback from the actual fill and exit latch.
    """

    def __init__(self, config: EmaIcmImpulseRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._bars_since_long_cross = 0
        self._bars_since_short_cross = 0
        self._impulsive1_long = False
        self._correction_long = False
        self._impulsive2_long = False
        self._impulsive1_short = False
        self._correction_short = False
        self._impulsive2_short = False
        self._long_seq_highs: list[float] = []
        self._short_seq_lows: list[float] = []
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_entry, short_entry = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._take_profit_hit(high, low, is_long=is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        if self._has_pending():
            return

        if long_entry and not is_long:
            risk = close - low
            entry = (OrderSide.BUY, close, low,
                     close + risk * float(self.config.risk_reward_multiplier))
        elif short_entry and not is_short:
            risk = high - close
            entry = (OrderSide.SELL, close, high,
                     close - risk * float(self.config.risk_reward_multiplier))
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        if not self._enter(side, price):
            return
        self._stop_price = stop
        self._take_profit_price = take_profit

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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
        self._clear_brackets()
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        # A recorded bracket stop is kept; the actual fill is the fallback reference.
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_price > 0.0:
            return low <= self._stop_price if is_long else high >= self._stop_price
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        return high >= self._take_profit_price if is_long else low <= self._take_profit_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ema = self._prev_ema
        self._ema.update_raw(close)

        long_entry = short_entry = False
        cross_up = cross_down = False
        if self._ema.initialized and prev_close is not None and prev_ema is not None:
            ema_val = float(self._ema.value)
            cross_up = prev_close <= prev_ema and close > ema_val
            cross_down = prev_close >= prev_ema and close < ema_val

        body_min = close * float(self.config.impulsive_body_min_pct) / 100.0
        bullish_impulse = close > open_px and (close - open_px) >= body_min
        bearish_impulse = close < open_px and (open_px - close) >= body_min
        bearish_correction = close < open_px
        bullish_correction = close > open_px

        if cross_up:
            self._bars_since_long_cross = 0
            self._impulsive1_long = False
            self._correction_long = False
            self._impulsive2_long = False
            self._long_seq_highs = []
        elif self._bars_since_long_cross >= 0:
            self._bars_since_long_cross += 1

        if cross_down:
            self._bars_since_short_cross = 0
            self._impulsive1_short = False
            self._correction_short = False
            self._impulsive2_short = False
            self._short_seq_lows = []
        elif self._bars_since_short_cross >= 0:
            self._bars_since_short_cross += 1

        if self._bars_since_long_cross == 1:
            self._impulsive1_long = bullish_impulse
            self._long_seq_highs = [high]
        if self._bars_since_long_cross == 2:
            self._correction_long = bearish_correction
            self._long_seq_highs.append(high)
        if self._bars_since_long_cross == 3 and len(self._long_seq_highs) >= 2:
            self._impulsive2_long = bullish_impulse and close > max(
                self._long_seq_highs[0],
                self._long_seq_highs[1],
            )

        if self._bars_since_short_cross == 1:
            self._impulsive1_short = bearish_impulse
            self._short_seq_lows = [low]
        if self._bars_since_short_cross == 2:
            self._correction_short = bullish_correction
            self._short_seq_lows.append(low)
        if self._bars_since_short_cross == 3 and len(self._short_seq_lows) >= 2:
            self._impulsive2_short = bearish_impulse and close < min(
                self._short_seq_lows[0],
                self._short_seq_lows[1],
            )

        if trade:
            if (
                self._bars_since_long_cross == 3
                and self._impulsive1_long
                and self._correction_long
                and self._impulsive2_long
            ):
                long_entry = True
            if (
                self._bars_since_short_cross == 3
                and self._impulsive1_short
                and self._correction_short
                and self._impulsive2_short
            ):
                short_entry = True

        if self._ema.initialized:
            self._prev_ema = float(self._ema.value)
        self._prev_close = close
        return long_entry, short_entry

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._prev_close = None
        self._prev_ema = None
        self._bars_since_long_cross = 0
        self._bars_since_short_cross = 0
        self._impulsive1_long = False
        self._correction_long = False
        self._impulsive2_long = False
        self._impulsive1_short = False
        self._correction_short = False
        self._impulsive2_short = False
        self._long_seq_highs = []
        self._short_seq_lows = []
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
