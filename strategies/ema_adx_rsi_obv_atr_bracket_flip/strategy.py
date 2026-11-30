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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-adx-rsi-obv-atr-bracket-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class EmaAdxRsiObvAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_lower: PositiveFloat = 40.0
    rsi_upper: PositiveFloat = 60.0
    atr_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    volatility_threshold: PositiveFloat = 1.5
    obv_sma_length: PositiveInt = 10
    take_profit_atr_mult: PositiveFloat = 2.5
    stop_loss_atr_mult: PositiveFloat = 1.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaAdxRsiObvAtrBracketFlip(Strategy):
    """EMA cross flip with ADX, RSI band, ATR volatility, OBV and ATR brackets.

    FMZ index 3892 (Multi-Indicator-Adaptive-Momentum-Crossover-Trading-System.md).
    Executable Pine: ``crossover/crossunder(ema9, ema21)`` when ADX>25, RSI 40–60,
    ATR>threshold, OBV>SMA(OBV,10); ``strategy.exit`` ATR multiples at entry. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine manual ADX on DM RMA preserved.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side (arming its ATR
    brackets) only once the strategy is flat with no working orders. The
    existing ATR stop/target is kept as the loss exit; a bracket hit cancels
    orders and latches reduce-only closes until actually flat, with no entry on
    that path.
    """

    def __init__(self, config: EmaAdxRsiObvAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.rsi_lower >= config.rsi_upper:
            raise ValueError("rsi_lower must be less than rsi_upper")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._plus_dm_rma = _WilderRma(int(config.adx_length))
        self._minus_dm_rma = _WilderRma(int(config.adx_length))
        self._adx_rma = _WilderRma(int(config.adx_length))
        self._obv = 0.0
        self._obv_history: deque[float] = deque(maxlen=int(config.obv_sma_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._adx = 0.0
        self._adx_ready = False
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        cross_up, cross_down = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending or ((is_long or is_short) and self._stop_price <= 0.0):
            # Restart without recorded stop state: fail closed.
            self._run_exit_latch(is_long, is_short)
            return
        if (is_long or is_short) and self._bracket_hit(high=high, low=low):
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return

        if self._has_pending() or (not cross_up and not cross_down):
            return

        close = bar.close.as_double()
        if cross_up and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif cross_down and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.handle_bar(bar)
        self._atr.handle_bar(bar)

        if self._prev_close is not None:
            if close > self._prev_close:
                self._obv += volume
            elif close < self._prev_close:
                self._obv -= volume
            self._obv_history.append(self._obv)

        if self._prev_high is not None and self._prev_low is not None:
            up_move = high - self._prev_high
            down_move = self._prev_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
            smoothed_plus = self._plus_dm_rma.update(plus_dm)
            smoothed_minus = self._minus_dm_rma.update(minus_dm)
            if smoothed_plus is not None and smoothed_minus is not None:
                denom = max(smoothed_plus + smoothed_minus, 1.0)
                dx = 100.0 * abs(smoothed_plus - smoothed_minus) / denom
                adx_r = self._adx_rma.update(dx)
                if adx_r is not None:
                    self._adx = adx_r
                    self._adx_ready = True

        cross_up = cross_down = False
        if (
            trade
            and self._prev_fast is not None
            and self._prev_slow is not None
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and len(self._obv_history) >= int(self.config.obv_sma_length)
            and self._adx_ready
        ):
            fast = float(self._ema_fast.value)
            slow = float(self._ema_slow.value)
            rsi = float(self._rsi.value)
            atr = float(self._atr.value)
            obv_sma = sum(self._obv_history) / len(self._obv_history)
            strong_trend = self._adx > float(self.config.adx_threshold)
            rsi_filter = rsi > float(self.config.rsi_lower) and rsi < float(self.config.rsi_upper)
            vol_filter = atr > float(self.config.volatility_threshold)
            vol_confirm = self._obv > obv_sma
            filters = strong_trend and rsi_filter and vol_filter and vol_confirm
            cross_up = (
                self._prev_fast <= self._prev_slow
                and fast > slow
                and filters
            )
            cross_down = (
                self._prev_fast >= self._prev_slow
                and fast < slow
                and filters
            )

        if self._ema_fast.initialized:
            self._prev_fast = float(self._ema_fast.value)
        if self._ema_slow.initialized:
            self._prev_slow = float(self._ema_slow.value)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        return cross_up, cross_down

    def _arm_brackets(self, *, long: bool, close: float) -> None:
        atr = float(self._atr.value)
        if long:
            self._stop_price = close - float(self.config.stop_loss_atr_mult) * atr
            self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr
        else:
            self._stop_price = close + float(self.config.stop_loss_atr_mult) * atr
            self._take_profit_price = close - float(self.config.take_profit_atr_mult) * atr

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        if self.portfolio.is_net_short(self.config.instrument_id):
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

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

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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
            self._arm_brackets(long=side == OrderSide.BUY, close=price)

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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._atr.reset()
        self._plus_dm_rma.reset()
        self._minus_dm_rma.reset()
        self._adx_rma.reset()
        self._obv = 0.0
        self._obv_history.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._adx = 0.0
        self._adx_ready = False
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
