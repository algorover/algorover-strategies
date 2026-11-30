from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-smoothed-ma-filter-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TripleSmoothedMaFilterBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_length: PositiveInt = 7
    signal_length: PositiveInt = 12
    trend_ma_length: PositiveInt = 200
    rsi_period: PositiveInt = 14
    rsi_threshold: PositiveInt = 50
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    take_profit_multiplier: PositiveFloat = 2.0
    use_trend_filter: bool = True
    use_rsi_filter: bool = True
    use_atr_filter: bool = True
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleSmoothedMaFilterBracketFlip(Strategy):
    """Triple-smoothed EMA crossover with RSI/ATR/200EMA filters and ATR brackets.

    FMZ index 4226 (Multi-Smoothed-Moving-Average-Dynamic-Crossover-Trend-Following-Strategy-with-Multiple-Confirmations.md).
    Long on ``crossunder(signal, triple_ma)``; short on ``crossover(signal, triple_ma)``;
    filters: close vs 200 EMA, RSI vs 50, ATR > SMA(ATR); brackets at 1.5x/2.0x ATR.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. The Pine 200% equity default is
    replaced by managed sizing.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source ATR stop/take-profit bracket (anchored at the entry
    signal close) is kept as the loss exit; a hit, or an open position without bracket
    state (e.g. after a restart), cancels open orders and closes reduce-only, latched
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe bracket exit and exit latch.
    """

    def __init__(self, config: TripleSmoothedMaFilterBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.smooth_length)
        sig_len = int(config.signal_length)
        self._ts1 = ExponentialMovingAverage(length)
        self._ts2 = ExponentialMovingAverage(length)
        self._ts3 = ExponentialMovingAverage(length)
        self._signal = ExponentialMovingAverage(sig_len)
        self._trend_ma = ExponentialMovingAverage(int(config.trend_ma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period))
        self._atr_ma = SimpleMovingAverage(int(config.atr_period))
        self._prev_signal: float | None = None
        self._prev_triple: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_sig, short_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and not self._exit_pending and self._bracket_hit(
            high, low, is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            if bracket_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or (not long_sig and not short_sig):
            return

        atr = float(self._atr.value) if self._atr.initialized else 0.0
        if long_sig and not is_long:
            entry = (OrderSide.BUY, close)
            self._stop_price = close - atr * float(self.config.atr_multiplier)
            self._take_profit_price = close + atr * float(self.config.take_profit_multiplier)
        elif short_sig and not is_short:
            entry = (OrderSide.SELL, close)
            self._stop_price = close + atr * float(self.config.atr_multiplier)
            self._take_profit_price = close - atr * float(self.config.take_profit_multiplier)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source ATR bracket; no bracket state for an open position means exit."""
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._ts1.update_raw(close)
        if self._ts1.initialized:
            self._ts2.update_raw(float(self._ts1.value))
        if self._ts2.initialized:
            self._ts3.update_raw(float(self._ts2.value))
        triple = float(self._ts3.value) if self._ts3.initialized else None
        if triple is not None:
            self._signal.update_raw(triple)
        self._trend_ma.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        if self._atr.initialized:
            self._atr_ma.update_raw(float(self._atr.value))

        long_sig = short_sig = False
        if (
            trade
            and triple is not None
            and self._signal.initialized
            and self._prev_signal is not None
            and self._prev_triple is not None
        ):
            sig = float(self._signal.value)
            trend_ok_long = not self.config.use_trend_filter or (
                self._trend_ma.initialized and close > float(self._trend_ma.value)
            )
            trend_ok_short = not self.config.use_trend_filter or (
                self._trend_ma.initialized and close < float(self._trend_ma.value)
            )
            rsi_val = float(self._rsi.value) if self._rsi.initialized else 50.0
            rsi_ok_long = not self.config.use_rsi_filter or rsi_val > float(self.config.rsi_threshold)
            rsi_ok_short = not self.config.use_rsi_filter or rsi_val < float(self.config.rsi_threshold)
            atr_ok = not self.config.use_atr_filter or (
                self._atr.initialized
                and self._atr_ma.initialized
                and float(self._atr.value) > float(self._atr_ma.value)
            )
            bull_cross = _crossed_under(self._prev_signal, self._prev_triple, sig, triple)
            bear_cross = _crossed_over(self._prev_signal, self._prev_triple, sig, triple)
            long_sig = bull_cross and trend_ok_long and rsi_ok_long and atr_ok
            short_sig = bear_cross and trend_ok_short and rsi_ok_short and atr_ok

        if triple is not None:
            self._prev_triple = triple
        if self._signal.initialized:
            self._prev_signal = float(self._signal.value)
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ts1.reset()
        self._ts2.reset()
        self._ts3.reset()
        self._signal.reset()
        self._trend_ma.reset()
        self._rsi.reset()
        self._atr.reset()
        self._atr_ma.reset()
        self._prev_signal = self._prev_triple = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
