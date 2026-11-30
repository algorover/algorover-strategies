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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-reversion-macd-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaReversionMacdAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_trend_fast_length: PositiveInt = 20
    ema_trend_slow_length: PositiveInt = 250
    ema_hidden_fast_length: PositiveInt = 2
    ema_hidden_mid_length: PositiveInt = 100
    ema_hidden_slow_length: PositiveInt = 300
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 5.0
    risk_reward_ratio: PositiveFloat = 1.5
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaReversionMacdAtrBracketFlip(Strategy):
    """EMA reversion window with MACD cross and ATR brackets.

    FMZ index 4206 (Multiple-EMA-Reversion-MACD-Trend-Confirmation-Strategy.md).
    Long when EMA20 above EMA250, hidden EMA2 between EMA100/EMA300, and MACD bullish
    cross; short mirrored. Stop at 5× ATR with 1.5 risk-reward target. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side, arming its ATR
    bracket, only once the strategy is flat with no working orders. The ATR
    stop/target fixed at entry is kept as the loss exit; a bracket hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaReversionMacdAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._pending_reversal: tuple[OrderSide, float, float] | None = None
        self._exit_pending = False
        self._last_atr = 0.0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_trend_fast = ExponentialMovingAverage(int(config.ema_trend_fast_length))
        self._ema_trend_slow = ExponentialMovingAverage(int(config.ema_trend_slow_length))
        self._ema_hidden_fast = ExponentialMovingAverage(int(config.ema_hidden_fast_length))
        self._ema_hidden_mid = ExponentialMovingAverage(int(config.ema_hidden_mid_length))
        self._ema_hidden_slow = ExponentialMovingAverage(int(config.ema_hidden_slow_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._vol_stop = 0.0
        self._take_profit = 0.0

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not self._exit_pending and (is_long or is_short) and self._vol_stop <= 0.0:
            # Restart without a recorded bracket: rebuild it from the actual average fill.
            average = self._average_fill()
            if average is None or self._last_atr <= 0.0:
                self._exit_pending = True
            else:
                self._arm_bracket(average, long=is_long, atr=self._last_atr)
        if not self._exit_pending and (is_long or is_short) and self._manage_exit(
            high, low, is_long=is_long,
        ):
            self._clear_bracket()
            self._exit_pending = True
        signals = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None or self._has_pending():
            return
        if signals["long"] and self.config.allow_long and not is_long:
            if is_short:
                self._clear_bracket()
                self._reverse(OrderSide.BUY, close, signals["atr"])
            else:
                self._enter(OrderSide.BUY, close, signals["atr"])
        elif signals["short"] and self.config.allow_short and not is_short:
            if is_long:
                self._clear_bracket()
                self._reverse(OrderSide.SELL, close, signals["atr"])
            else:
                self._enter(OrderSide.SELL, close, signals["atr"])

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        for ema in (
            self._ema_trend_fast,
            self._ema_trend_slow,
            self._ema_hidden_fast,
            self._ema_hidden_mid,
            self._ema_hidden_slow,
            self._macd_fast,
            self._macd_slow,
        ):
            ema.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not all(
            x.initialized
            for x in (
                self._ema_trend_fast,
                self._ema_trend_slow,
                self._ema_hidden_fast,
                self._ema_hidden_mid,
                self._ema_hidden_slow,
                self._macd_fast,
                self._macd_slow,
                self._atr,
            )
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        ema1 = float(self._ema_trend_fast.value)
        ema2 = float(self._ema_trend_slow.value)
        ema3 = float(self._ema_hidden_fast.value)
        ema4 = float(self._ema_hidden_mid.value)
        ema5 = float(self._ema_hidden_slow.value)
        atr = float(self._atr.value)
        self._last_atr = atr
        long_sig = short_sig = False
        if trade:
            bullish = ema1 > ema2 and ema3 > ema5 and ema3 < ema4
            bearish = ema1 < ema2 and ema3 < ema5 and ema3 > ema4
            macd_bull = _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
            macd_bear = _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
            long_sig = bullish and macd_bull
            short_sig = bearish and macd_bear
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "atr": atr}

    def _arm_bracket(self, close: float, *, long: bool, atr: float) -> None:
        mult = float(self.config.atr_multiplier)
        rr = float(self.config.risk_reward_ratio)
        risk = atr * mult
        if long:
            self._vol_stop = close - risk
            self._take_profit = close + risk * rr
        else:
            self._vol_stop = close + risk
            self._take_profit = close - risk * rr

    def _manage_exit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._vol_stop <= 0.0:
            return False
        if is_long:
            return low <= self._vol_stop or high >= self._take_profit
        return high >= self._vol_stop or low <= self._take_profit

    def _clear_bracket(self) -> None:
        self._vol_stop = 0.0
        self._take_profit = 0.0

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

    def _reverse(self, side: OrderSide, price: float, atr: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price, atr)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float, atr: float) -> None:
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
        self._arm_bracket(price, long=side == OrderSide.BUY, atr=atr)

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in (
            self._ema_trend_fast,
            self._ema_trend_slow,
            self._ema_hidden_fast,
            self._ema_hidden_mid,
            self._ema_hidden_slow,
            self._macd_fast,
            self._macd_slow,
            self._macd_signal,
        ):
            ema.reset()
        self._atr.reset()
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._last_atr = 0.0
        self._pending_reversal = None
        self._exit_pending = False
        self._clear_bracket()
