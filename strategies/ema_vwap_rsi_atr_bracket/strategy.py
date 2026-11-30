from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-vwap-rsi-atr-bracket"


class EmaVwapRsiAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 9
    ema_long: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaVwapRsiAtrBracket(Strategy):
    """EMA cross with VWAP/RSI confirmation and ATR bracket exits.

    FMZ index 3292 (Multi-Timeframe-Exponential-Moving-Average-Momentum-Trading-Strategy-with-Volume-Weighted-Average-Price-and-RSI-Confirmation.md).
    Long on 9/21 cross with close>VWAP and RSI>50; short mirror. ATR×1.5 stop
    and 2:1 reward at entry. Source ``period: 1h`` on ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The ATR stop/target is fixed at entry and checked on
    completed bars; a hit cancels open orders and closes reduce-only through a latch that
    repeats until actually flat with nothing pending. A position without recorded bracket
    levels (for example after a restart) is closed through the same latch. An opposite
    signal closes the old side reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: EmaVwapRsiAtrBracketConfig) -> None:
        super().__init__(config)
        if config.ema_short >= config.ema_long:
            raise ValueError("ema_short must be less than ema_long")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._prev_short: float | None = None
        self._prev_long: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        atr_val = signals["atr"]
        mult = float(self.config.atr_multiplier)
        rr = float(self.config.risk_reward_ratio)
        if signals["long"] and not is_long:
            side, opposite_open = OrderSide.BUY, is_short
            stop = close - atr_val * mult
            take_profit = close + (close - stop) * rr
        elif signals["short"] and not is_short:
            side, opposite_open = OrderSide.SELL, is_long
            stop = close + atr_val * mult
            take_profit = close - (stop - close) * rr
        else:
            return
        if opposite_open:
            # Close the opposite side first; open only once actually flat.
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            self._deferred_entry = (side, close, stop, take_profit)
            return
        self._enter(side, close, stop=stop, take_profit=take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop=stop, take_profit=take_profit)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            # No recorded bracket (e.g. restart or external position): exit, never hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        prev_short = self._prev_short
        prev_long = self._prev_long
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and prev_short is not None
            and prev_long is not None
        ):
            if self._ema_short.initialized and self._ema_long.initialized:
                self._prev_short = float(self._ema_short.value)
                self._prev_long = float(self._ema_long.value)
            return None
        short_val = float(self._ema_short.value)
        long_val = float(self._ema_long.value)
        rsi_val = float(self._rsi.value)
        atr_val = float(self._atr.value)
        long_cond = (
            crossed_over(prev_short, prev_long, short_val, long_val)
            and close > vwap
            and rsi_val > float(self.config.rsi_midline)
        )
        short_cond = (
            crossed_under(prev_short, prev_long, short_val, long_val)
            and close < vwap
            and rsi_val < float(self.config.rsi_midline)
        )
        self._prev_short, self._prev_long = short_val, long_val
        if not trade:
            return None
        return {"long": long_cond, "short": short_cond, "atr": atr_val}

    def _enter(
        self,
        side: OrderSide,
        price: float,
        *,
        stop: float,
        take_profit: float,
    ) -> None:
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
        self._stop_price = stop
        self._take_profit_price = take_profit

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._prev_short = self._prev_long = None
        self._clear_brackets()
