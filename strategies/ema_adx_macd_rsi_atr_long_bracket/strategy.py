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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-adx-macd-rsi-atr-long-bracket"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class EmaAdxMacdRsiAtrLongBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 8
    slow_ema_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 1.5
    atr_profit_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaAdxMacdRsiAtrLongBracket(Strategy):
    """Long-only EMA cross with ADX, MACD, RSI filters and ATR brackets.

    FMZ index 3897 — Multi-Indicator-Crossover-Dynamic-Stop-Loss-Trend-Following-Strategy.md.
    Enter long on fast/slow EMA crossover when ADX exceeds 25, MACD line is above signal,
    and RSI is below 70. Brackets set at entry from ATR multiples (1.5x stop, 2x target).
    Pine trailing-stop parameters are omitted; static ATR brackets only. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one long netting position. Openings are sized by
    the shared capital-fraction decision against the Runtime exposure snapshot
    and only when flat with no working orders. The existing ATR stop/target
    (fixed at entry) is kept as the loss exit; a bracket hit cancels orders and
    latches reduce-only closes until actually flat, with no entry on that path.
    """

    def __init__(self, config: EmaAdxMacdRsiAtrLongBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._pending_reversal = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        long_entry = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_price <= 0.0):
            # Restart without recorded stop state: fail closed.
            self._run_exit_latch(is_long, False)
            return
        if long_entry is None or self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long and self._brackets_hit(high, low):
            self._clear_brackets()
            self._run_exit_latch(is_long, False)
            return

        if long_entry and not is_long and not self._open_positions():
            atr = float(self._atr.value) if self._atr.initialized else 0.0
            self._set_brackets(close, atr)
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow

        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update_raw(high, low, close)

        if not all(
            x.initialized
            for x in (self._fast_ema, self._slow_ema, self._rsi, self._macd_fast, self._macd_slow, self._atr)
        ):
            if self._fast_ema.initialized and self._slow_ema.initialized:
                self._prev_fast = float(self._fast_ema.value)
                self._prev_slow = float(self._slow_ema.value)
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._prev_fast = float(self._fast_ema.value)
            self._prev_slow = float(self._slow_ema.value)
            return None

        adx_val = self._update_adx(high, low, close)
        if adx_val is None or prev_fast is None or prev_slow is None:
            self._prev_fast = float(self._fast_ema.value)
            self._prev_slow = float(self._slow_ema.value)
            return None

        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        rsi_val = float(self._rsi.value) * 100.0
        signal_line = float(self._macd_signal.value)
        long_entry = (
            crossed_over(prev_fast, prev_slow, fast, slow)
            and adx_val > float(self.config.adx_threshold)
            and macd_line > signal_line
            and rsi_val < float(self.config.rsi_overbought)
        )

        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return None
        return long_entry

    def _update_adx(self, high: float, low: float, close: float) -> float | None:
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        period = int(self.config.adx_length)
        self._tr_rma = _rma_step(self._tr_rma, tr, period)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, period)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, period)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._adx_rma = _rma_step(self._adx_rma, dx, period)
        return self._adx_rma

    def _set_brackets(self, close: float, atr: float) -> None:
        self._stop_price = close - float(self.config.atr_stop_multiplier) * atr
        self._take_profit_price = close + float(self.config.atr_profit_multiplier) * atr

    def _brackets_hit(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr.reset()
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._adx_rma = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
